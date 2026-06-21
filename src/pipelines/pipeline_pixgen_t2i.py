# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import inspect
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import deprecate, is_torch_xla_available, logging, replace_example_docstring
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

from src.diffusion.base.guidance import simple_guidance_fn
from src.diffusion.base.sampling import BaseSampler
from src.diffusion.flow_matching.adam_sampling import AdamLMSamplerJiT
from src.diffusion.flow_matching.scheduling import LinearScheduler
from src.models.autoencoder.base import BaseAE, fp2uint8
from src.models.conditioner.base import BaseConditioner
from src.pipelines.loading import build_components_from_config, load_ema_denoiser_weights
from src.pipelines.pipeline_output import PixelGenPipelineOutput

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False

logger = logging.get_logger(__name__)

EXAMPLE_DOC_STRING = r"""
    Examples:
        ```py
        >>> from pathlib import Path
        >>> import torch
        >>> from diffusers import DiffusionPipeline

        >>> # Local one-stop custom pipeline loading
        >>> model_dir = Path("/path/to/pixelgen-diffusers/pixelgen-xxl-t2i")
        >>> dtype = torch.bfloat16
        >>> pipe = DiffusionPipeline.from_pretrained(
        ...     str(model_dir),
        ...     local_files_only=True,
        ...     custom_pipeline=str(model_dir / "pipeline.py"),
        ...     trust_remote_code=True,
        ...     torch_dtype=dtype,
        ... )
        >>> pipe = pipe.to("cuda")

        >>> prompt = "A beautiful woman standing in a sunlit garden"
        >>> output = pipe(prompt=prompt, num_inference_steps=25, guidance_scale=4.0)
        >>> image = output.images[0]

        >>> # Hugging Face Hub style model id: UserID/RepoID
        >>> # RepoID is usually like "pixelgen-diffusers"
        >>> # Example: "zehongma/pixelgen-diffusers"
        ```
"""


class PixelGenT2IPipeline(DiffusionPipeline):
    r"""
    Pipeline for text-to-image generation with PixelGen flow-matching models.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods
    implemented for all pipelines (downloading, saving, running on a particular device, etc.).

    Args:
        vae ([`src.models.autoencoder.base.BaseAE`]):
            Pixel autoencoder used for encode/decode in pixel space.
        transformer ([`src.models.transformer.JiT_T2I.JiT_T2I`]):
            Text-conditioned JiT transformer that predicts flow velocities.
        text_encoder ([`src.models.conditioner.base.BaseConditioner`]):
            Text conditioner that produces prompt and negative prompt embeddings.
        sampler ([`src.diffusion.base.sampling.BaseSampler`]):
            Flow-matching sampler used during inference.
    """

    model_cpu_offload_seq = "text_encoder->transformer->vae"
    _callback_tensor_inputs = ["latents", "prompt_embeds", "negative_prompt_embeds"]

    def __init__(
        self,
        vae: BaseAE,
        transformer: torch.nn.Module,
        text_encoder: BaseConditioner,
        sampler: BaseSampler | None = None,
        default_height: int = 512,
        default_width: int = 512,
    ):
        super().__init__()

        if sampler is None:
            sampler = AdamLMSamplerJiT(
                order=2,
                scheduler=LinearScheduler(),
                guidance_fn=simple_guidance_fn,
                num_steps=25,
                guidance=4.0,
                timeshift=3.0,
            )

        self.register_modules(vae=vae, transformer=transformer, text_encoder=text_encoder, sampler=sampler)
        self.register_to_config(default_height=default_height, default_width=default_width)
        self.vae_scale_factor = 1
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self._tmp_dir: tempfile.TemporaryDirectory | None = None

    @property
    def guidance_scale(self) -> float:
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1.0

    @property
    def num_timesteps(self) -> int:
        return self._num_timesteps

    @property
    def interrupt(self) -> bool:
        return self._interrupt

    @classmethod
    def from_config_and_checkpoint(
        cls,
        config_path: str | Path,
        checkpoint_path: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        sampler_kwargs: dict[str, Any] | None = None,
    ) -> "PixelGenT2IPipeline":
        r"""
        Build a pipeline from a YAML config and a Lightning checkpoint.

        Args:
            config_path (`str` or `Path`):
                Path to the YAML config used for model construction.
            checkpoint_path (`str` or `Path`):
                Path to the Lightning checkpoint containing EMA denoiser weights.
            device (`str` or `torch.device`, *optional*, defaults to `"cuda"`):
                Device to move the pipeline to.
            dtype (`torch.dtype`, *optional*, defaults to `torch.bfloat16`):
                Dtype used for inference.
            sampler_kwargs (`dict`, *optional*):
                Optional keyword arguments forwarded to the sampler constructor.

        Returns:
            [`PixelGenT2IPipeline`]: Loaded pipeline ready for inference.
        """
        components = build_components_from_config(config_path)
        denoiser = load_ema_denoiser_weights(components["denoiser"], checkpoint_path)
        denoiser.eval()

        config = components["config"]
        sampler_config = config.model.get("diffusion_sampler")
        if sampler_config is not None:
            sampler_class_module, sampler_class_name = sampler_config.class_path.rsplit(".", 1)
            sampler_module = __import__(sampler_class_module, fromlist=[sampler_class_name])
            sampler_cls = getattr(sampler_module, sampler_class_name)
            sampler_init_args = dict(sampler_config.get("init_args", {}))
            if sampler_kwargs:
                sampler_init_args.update(sampler_kwargs)
            if "guidance_fn" in sampler_init_args and isinstance(sampler_init_args["guidance_fn"], str):
                guidance_module, guidance_name = sampler_init_args["guidance_fn"].rsplit(".", 1)
                guidance_mod = __import__(guidance_module, fromlist=[guidance_name])
                sampler_init_args["guidance_fn"] = getattr(guidance_mod, guidance_name)
            if "scheduler" in sampler_init_args and isinstance(sampler_init_args["scheduler"], str):
                scheduler_module, scheduler_name = sampler_init_args["scheduler"].rsplit(".", 1)
                scheduler_mod = __import__(scheduler_module, fromlist=[scheduler_name])
                sampler_init_args["scheduler"] = getattr(scheduler_mod, scheduler_name)()
            sampler = sampler_cls(**sampler_init_args)
        else:
            sampler = AdamLMSamplerJiT(
                order=2,
                scheduler=LinearScheduler(),
                guidance_fn=simple_guidance_fn,
                num_steps=25,
                guidance=4.0,
                timeshift=3.0,
            )

        default_height = int(config.model.denoiser.init_args.get("input_size", 512))
        default_width = default_height

        pipe = cls(
            vae=components["vae"],
            transformer=denoiser,
            text_encoder=components["conditioner"],
            sampler=sampler,
            default_height=default_height,
            default_width=default_width,
        )
        return pipe.to(device=device, dtype=dtype)

    def encode_prompt(
        self,
        prompt: str | list[str],
        device: torch.device,
        num_images_per_prompt: int,
        do_classifier_free_guidance: bool,
        negative_prompt: str | list[str] | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        r"""
        Encode prompts into text embeddings using the configured text encoder.

        Args:
            prompt (`str` or `list[str]`, *optional*):
                Prompt or prompts to encode.
            device (`torch.device`):
                Torch device used for encoding.
            num_images_per_prompt (`int`):
                Number of images to generate per prompt.
            do_classifier_free_guidance (`bool`):
                Whether classifier-free guidance is enabled.
            negative_prompt (`str` or `list[str]`, *optional*):
                Negative prompt or prompts.
            prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed prompt embeddings.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed negative prompt embeddings.

        Returns:
            `tuple`: A tuple of prompt embeddings and negative prompt embeddings.
        """
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
            prompts = [prompt] * num_images_per_prompt
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
            prompts = [item for item in prompt for _ in range(num_images_per_prompt)]
        else:
            batch_size = prompt_embeds.shape[0]
            prompts = None

        if prompt_embeds is None:
            condition, uncondition = self.text_encoder(prompts, {"negative_prompt": negative_prompt})
            prompt_embeds = condition
            negative_prompt_embeds = uncondition
        elif negative_prompt_embeds is None and do_classifier_free_guidance:
            _, negative_prompt_embeds = self.text_encoder(
                [""] * batch_size,
                {"negative_prompt": negative_prompt},
            )
            if num_images_per_prompt > 1:
                negative_prompt_embeds = negative_prompt_embeds.repeat_interleave(num_images_per_prompt, dim=0)

        prompt_embeds = prompt_embeds.to(device=device)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(device=device)

        return prompt_embeds, negative_prompt_embeds

    def decode_latents(self, latents: torch.Tensor) -> np.ndarray:
        r"""
        Decode model latents/images to a float32 numpy array in `[0, 1]`.

        Args:
            latents (`torch.Tensor`):
                Model output tensor in pixel space.

        Returns:
            `np.ndarray`: Decoded images with shape `(batch, height, width, channels)`.
        """
        images = self.vae.decode(latents)
        images = fp2uint8(images)
        images = images.permute(0, 2, 3, 1).cpu().float().numpy() / 255.0
        return images

    def prepare_extra_step_kwargs(self, generator: torch.Generator | list[torch.Generator] | None, eta: float) -> dict[str, Any]:
        r"""
        Prepare extra keyword arguments accepted by the active sampler implementation.

        Args:
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Random generator used when the sampler supports it.
            eta (`float`, *optional*, defaults to `0.0`):
                DDIM-style eta value kept for API compatibility.

        Returns:
            `dict`: Extra keyword arguments for sampler stepping.
        """
        accepts_eta = "eta" in set(inspect.signature(self.sampler.forward).parameters.keys())
        extra_step_kwargs: dict[str, Any] = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        accepts_generator = "generator" in set(inspect.signature(self.sampler.forward).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    def check_inputs(
        self,
        prompt: str | list[str] | None,
        height: int,
        width: int,
        callback_steps: int | None,
        negative_prompt: str | list[str] | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        callback_on_step_end_tensor_inputs: list[str] | None = None,
    ) -> None:
        r"""
        Validate user inputs before running inference.

        Args:
            prompt (`str` or `list[str]`, *optional*):
                Prompt or prompts for image generation.
            height (`int`):
                Output image height in pixels.
            width (`int`):
                Output image width in pixels.
            callback_steps (`int`, *optional*):
                Deprecated callback interval kept for compatibility.
            negative_prompt (`str` or `list[str]`, *optional*):
                Negative prompt or prompts.
            prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed prompt embeddings.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed negative prompt embeddings.
            callback_on_step_end_tensor_inputs (`list[str]`, *optional*):
                Tensor names passed to step-end callbacks.
        """
        if height % 32 != 0 or width % 32 != 0:
            raise ValueError(f"`height` and `width` must be divisible by 32 but are {height} and {width}.")

        if callback_steps is not None and (not isinstance(callback_steps, int) or callback_steps <= 0):
            raise ValueError(
                f"`callback_steps` has to be a positive integer but is {callback_steps} of type {type(callback_steps)}."
            )

        if callback_on_step_end_tensor_inputs is not None and not all(
            key in self._callback_tensor_inputs for key in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, "
                f"but found {[key for key in callback_on_step_end_tensor_inputs if key not in self._callback_tensor_inputs]}"
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please provide only one."
            )
        if prompt is None and prompt_embeds is None:
            raise ValueError("Provide either `prompt` or `prompt_embeds`.")
        if prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")

        if negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                "Cannot forward both `negative_prompt` and `negative_prompt_embeds`. Please provide only one."
            )

        if prompt_embeds is not None and negative_prompt_embeds is not None and prompt_embeds.shape != negative_prompt_embeds.shape:
            raise ValueError(
                "`prompt_embeds` and `negative_prompt_embeds` must have the same shape when passed directly, but got "
                f"`prompt_embeds` {prompt_embeds.shape} != `negative_prompt_embeds` {negative_prompt_embeds.shape}."
            )

    def prepare_latents(
        self,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | list[torch.Generator] | None,
        latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        Prepare initial noise latents for flow-matching sampling.

        Args:
            batch_size (`int`):
                Number of images to generate.
            num_channels_latents (`int`):
                Number of channels in the latent/image tensor.
            height (`int`):
                Image height in pixels.
            width (`int`):
                Image width in pixels.
            dtype (`torch.dtype`):
                Dtype of the returned latents.
            device (`torch.device`):
                Device of the returned latents.
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Random generator for deterministic sampling.
            latents (`torch.Tensor`, *optional*):
                Pre-generated latents.

        Returns:
            `torch.Tensor`: Initial noise tensor.
        """
        shape = (batch_size, num_channels_latents, height, width)
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device=device, dtype=dtype)
        return latents

    def _get_tmp_dir(self) -> tempfile.TemporaryDirectory:
        if self._tmp_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="pixelgen_traj_gifs_")
        return self._tmp_dir

    def _decode_images_to_pil(self, samples: torch.Tensor) -> list[Image.Image]:
        images = self.decode_latents(samples)
        if isinstance(images, np.ndarray):
            return self.numpy_to_pil(images)
        return images

    def _decode_trajectories(self, trajectories: list[torch.Tensor]) -> list[str]:
        tmp_dir = self._get_tmp_dir()
        animations: list[str] = []
        stacked = torch.stack(trajectories, dim=0).permute(1, 0, 2, 3, 4)
        for sample_idx in range(stacked.shape[0]):
            frames = self._decode_images_to_pil(stacked[sample_idx])
            gif_filename = f"{random.randint(0, 100000)}.gif"
            gif_path = os.path.join(tmp_dir.name, gif_filename)
            frames[0].save(
                gif_path,
                format="GIF",
                append_images=frames[1:],
                save_all=True,
                duration=200,
                loop=0,
            )
            animations.append(gif_path)
        return animations

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        prompt: str | list[str] | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 25,
        guidance_scale: float = 4.0,
        negative_prompt: str | list[str] | None = None,
        num_images_per_prompt: int = 1,
        eta: float = 0.0,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        output_type: str | None = "pil",
        return_dict: bool = True,
        return_trajectories: bool = False,
        order: int | None = None,
        timeshift: float | None = None,
        callback_on_step_end: Callable[..., Any] | PipelineCallback | MultiPipelineCallbacks | None = None,
        callback_on_step_end_tensor_inputs: list[str] | None = None,
        **kwargs,
    ) -> PixelGenPipelineOutput | tuple:
        r"""
        Generate images from text prompts.

        Args:
            prompt (`str` or `list[str]`, *optional*):
                Prompt or prompts used to guide image generation.
            height (`int`, *optional*, defaults to `self.config.default_height`):
                Height of the generated image in pixels.
            width (`int`, *optional*, defaults to `self.config.default_width`):
                Width of the generated image in pixels.
            num_inference_steps (`int`, *optional*, defaults to `25`):
                Number of flow-matching solver steps.
            guidance_scale (`float`, *optional*, defaults to `4.0`):
                Classifier-free guidance scale. Values above `1.0` enable guidance.
            negative_prompt (`str` or `list[str]`, *optional*):
                Negative prompt or prompts.
            num_images_per_prompt (`int`, *optional*, defaults to `1`):
                Number of images generated per prompt.
            eta (`float`, *optional*, defaults to `0.0`):
                Compatibility argument for scheduler-style APIs.
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Random generator for deterministic sampling.
            latents (`torch.Tensor`, *optional*):
                Optional pre-generated initial noise.
            prompt_embeds (`torch.Tensor`, *optional*):
                Optional precomputed prompt embeddings.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Optional precomputed negative prompt embeddings.
            output_type (`str`, *optional*, defaults to `"pil"`):
                Output format. Choose `"pil"`, `"np"`, or `"latent"`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`PixelGenPipelineOutput`].
            return_trajectories (`bool`, *optional*, defaults to `False`):
                Whether to also return GIF paths for intermediate trajectories.
            order (`int`, *optional*):
                Adams LMS solver order override.
            timeshift (`float`, *optional*):
                Timestep shift override for the sampler.
            callback_on_step_end (`Callable`, `PipelineCallback`, or `MultiPipelineCallbacks`, *optional*):
                Callback executed at the end of each denoising step.
            callback_on_step_end_tensor_inputs (`list[str]`, *optional*):
                Tensor names forwarded to the step-end callback.

        Examples:

        Returns:
            [`~pipelines.PixelGenPipelineOutput`] or `tuple`:
                Generated images and optional trajectory GIF paths.
        """
        callback = kwargs.pop("callback", None)
        callback_steps = kwargs.pop("callback_steps", None)

        if callback is not None:
            deprecate(
                "callback",
                "1.0.0",
                "Passing `callback` as an input argument to `__call__` is deprecated, consider using `callback_on_step_end`",
            )
        if callback_steps is not None:
            deprecate(
                "callback_steps",
                "1.0.0",
                "Passing `callback_steps` as an input argument to `__call__` is deprecated, consider using `callback_on_step_end`",
            )

        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        if callback_on_step_end_tensor_inputs is None:
            callback_on_step_end_tensor_inputs = ["latents"]

        if height is None:
            height = self.config.default_height
        if width is None:
            width = self.config.default_width

        height = height // 32 * 32
        width = width // 32 * 32

        # 1. Check inputs
        self.check_inputs(
            prompt,
            height,
            width,
            callback_steps,
            negative_prompt,
            prompt_embeds,
            negative_prompt_embeds,
            callback_on_step_end_tensor_inputs,
        )

        self._guidance_scale = guidance_scale
        self._interrupt = False

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device
        effective_batch_size = batch_size * num_images_per_prompt

        # 3. Encode input prompt
        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt,
            device,
            num_images_per_prompt,
            self.do_classifier_free_guidance,
            negative_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
        )

        # 4. Prepare timesteps / sampler
        self.sampler.num_steps = num_inference_steps
        self.sampler.guidance = guidance_scale
        if order is not None:
            self.sampler.order = order
        if timeshift is not None:
            self.sampler.timeshift = timeshift
            if hasattr(self.sampler, "timesteps"):
                last_step = getattr(self.sampler, "last_step", 1.0 / num_inference_steps)
                timesteps = torch.linspace(0.0, 1 - last_step, num_inference_steps)
                timesteps = torch.cat([timesteps, torch.tensor([1.0])], dim=0)
                from src.diffusion.flow_matching.adam_sampling import shift_respace_fn

                self.sampler.timesteps = shift_respace_fn(timesteps, timeshift)
                self.sampler.timedeltas = self.sampler.timesteps[1:] - self.sampler.timesteps[:-1]
                if hasattr(self.sampler, "_reparameterize_coeffs"):
                    self.sampler._reparameterize_coeffs()
        self._num_timesteps = num_inference_steps

        # 5. Prepare latent variables
        num_channels_latents = self.transformer.in_channels
        latents = self.prepare_latents(
            effective_batch_size,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )

        # 6. Prepare extra step kwargs
        _ = self.prepare_extra_step_kwargs(generator, eta)

        # 7. Run denoising loop
        if hasattr(self.transformer, "decoder_patch_scaling_h"):
            self.transformer.decoder_patch_scaling_h = height / self.config.default_height
            self.transformer.decoder_patch_scaling_w = width / self.config.default_width

        if return_trajectories:
            samples, trajectories = self.sampler(
                self.transformer,
                latents,
                prompt_embeds,
                negative_prompt_embeds,
                return_x_trajs=True,
            )
            trajectory_paths = self._decode_trajectories(trajectories)
        else:
            samples = self.sampler(self.transformer, latents, prompt_embeds, negative_prompt_embeds)
            trajectory_paths = None

        if XLA_AVAILABLE:
            xm.mark_step()

        if output_type == "latent":
            images = samples
        else:
            images = self.decode_latents(samples)
            if output_type == "pil":
                images = self.numpy_to_pil(images)

        self.maybe_free_model_hooks()

        if not return_dict:
            if return_trajectories:
                return (images, trajectory_paths)
            return (images,)

        return PixelGenPipelineOutput(images=images, trajectories=trajectory_paths)
