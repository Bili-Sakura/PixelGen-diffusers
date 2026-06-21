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
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput
from diffusers.utils import is_torch_xla_available, logging, replace_example_docstring
from diffusers.utils.torch_utils import randn_tensor

from src.diffusion.base.guidance import simple_guidance_fn
from src.diffusion.base.sampling import BaseSampler
from src.diffusion.flow_matching.scheduling import LinearScheduler
from src.models.autoencoder.base import BaseAE, fp2uint8
from src.models.conditioner.base import BaseConditioner
from src.pipelines.imagenet_labels import build_label_lookup, load_imagenet_id2label
from src.pipelines.loading import build_components_from_config, load_ema_denoiser_weights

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

        >>> model_dir = Path("/path/to/pixelgen-diffusers/pixelgen-xl-c2i")
        >>> dtype = torch.bfloat16
        >>> pipe = DiffusionPipeline.from_pretrained(
        ...     str(model_dir),
        ...     local_files_only=True,
        ...     custom_pipeline=str(model_dir / "pipeline.py"),
        ...     trust_remote_code=True,
        ...     torch_dtype=dtype,
        ... )
        >>> pipe = pipe.to("cuda")

        >>> words = ["white shark", "umbrella"]
        >>> class_ids = pipe.get_label_ids(words)
        >>> generator = torch.manual_seed(33)
        >>> output = pipe(class_labels=class_ids, num_inference_steps=50, guidance_scale=2.25, generator=generator)
        >>> image = output.images[0]
        ```
"""


class PixelGenDiTPipeline(DiffusionPipeline):
    r"""
    Pipeline for ImageNet class-conditional image generation with PixelGen JiT models.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods
    implemented for all pipelines (downloading, saving, running on a particular device, etc.).

    Args:
        transformer ([`src.models.transformer.JiT.JiT`]):
            Class-conditioned JiT transformer.
        vae ([`src.models.autoencoder.base.BaseAE`]):
            Pixel autoencoder used for encode/decode in pixel space.
        conditioner ([`src.models.conditioner.base.BaseConditioner`]):
            Class-label conditioner.
        sampler ([`src.diffusion.base.sampling.BaseSampler`]):
            Flow-matching sampler used during inference.
    """

    model_cpu_offload_seq = "transformer->vae"

    def __init__(
        self,
        transformer: torch.nn.Module,
        vae: BaseAE,
        conditioner: BaseConditioner,
        sampler: BaseSampler,
        id2label: dict[int, str] | None = None,
    ):
        super().__init__()
        self.register_modules(transformer=transformer, vae=vae, conditioner=conditioner, sampler=sampler)
        self.labels = build_label_lookup(id2label)
        self.vae_scale_factor = 1
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self.register_to_config(
            sample_size=getattr(transformer, "input_size", 256),
            null_class=getattr(conditioner, "null_condition", 1000),
        )

    @property
    def guidance_scale(self) -> float:
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1.0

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
        id2label: dict[int, str] | None = None,
    ) -> "PixelGenDiTPipeline":
        r"""
        Build a class-conditional pipeline from a YAML config and Lightning checkpoint.

        Args:
            config_path (`str` or `Path`):
                Path to the YAML config used for model construction.
            checkpoint_path (`str` or `Path`):
                Path to the Lightning checkpoint containing EMA denoiser weights.
            device (`str` or `torch.device`, *optional*, defaults to `"cuda"`):
                Device to move the pipeline to.
            dtype (`torch.dtype`, *optional*, defaults to `torch.bfloat16`):
                Dtype used for inference.
            id2label (`dict[int, str]`, *optional*):
                Optional ImageNet id-to-label mapping. When omitted, the default mapping is downloaded.

        Returns:
            [`PixelGenDiTPipeline`]: Loaded pipeline ready for inference.
        """
        components = build_components_from_config(config_path)
        denoiser = load_ema_denoiser_weights(components["denoiser"], checkpoint_path)
        denoiser.eval()

        config = components["config"]
        sampler_config = config.model.diffusion_sampler
        sampler_class_module, sampler_class_name = sampler_config.class_path.rsplit(".", 1)
        sampler_module = __import__(sampler_class_module, fromlist=[sampler_class_name])
        sampler_cls = getattr(sampler_module, sampler_class_name)
        sampler_init_args = dict(sampler_config.get("init_args", {}))
        if "guidance_fn" in sampler_init_args and isinstance(sampler_init_args["guidance_fn"], str):
            guidance_module, guidance_name = sampler_init_args["guidance_fn"].rsplit(".", 1)
            guidance_mod = __import__(guidance_module, fromlist=[guidance_name])
            sampler_init_args["guidance_fn"] = getattr(guidance_mod, guidance_name)
        if "scheduler" in sampler_init_args and isinstance(sampler_init_args["scheduler"], str):
            scheduler_module, scheduler_name = sampler_init_args["scheduler"].rsplit(".", 1)
            scheduler_mod = __import__(scheduler_module, fromlist=[scheduler_name])
            sampler_init_args["scheduler"] = getattr(scheduler_mod, scheduler_name)()
        if "w_scheduler" in sampler_init_args and isinstance(sampler_init_args["w_scheduler"], str):
            w_scheduler_module, w_scheduler_name = sampler_init_args["w_scheduler"].rsplit(".", 1)
            w_scheduler_mod = __import__(w_scheduler_module, fromlist=[w_scheduler_name])
            sampler_init_args["w_scheduler"] = getattr(w_scheduler_mod, w_scheduler_name)()
        if "step_fn" in sampler_init_args and isinstance(sampler_init_args["step_fn"], str):
            step_module, step_name = sampler_init_args["step_fn"].rsplit(".", 1)
            step_mod = __import__(step_module, fromlist=[step_name])
            sampler_init_args["step_fn"] = getattr(step_mod, step_name)
        sampler = sampler_cls(**sampler_init_args)

        if id2label is None:
            id2label = load_imagenet_id2label()

        pipe = cls(
            transformer=denoiser,
            vae=components["vae"],
            conditioner=components["conditioner"],
            sampler=sampler,
            id2label=id2label,
        )
        return pipe.to(device=device, dtype=dtype)

    def get_label_ids(self, label: str | list[str]) -> list[int]:
        r"""
        Map ImageNet label strings to class ids.

        Args:
            label (`str` or `list[str]`):
                Label strings to be mapped to class ids.

        Returns:
            `list[int]`: Class ids processed by the pipeline.
        """
        if isinstance(label, str):
            label = [label]

        class_ids = []
        for item in label:
            if item not in self.labels:
                raise ValueError(
                    f"{item} does not exist. Please make sure to select one of the following labels:\n {self.labels}."
                )
            class_ids.append(self.labels[item])
        return class_ids

    def check_inputs(
        self,
        class_labels: list[int],
        height: int,
        width: int,
    ) -> None:
        r"""
        Validate class labels and output resolution.

        Args:
            class_labels (`list[int]`):
                ImageNet class ids.
            height (`int`):
                Output image height in pixels.
            width (`int`):
                Output image width in pixels.
        """
        if not isinstance(class_labels, list) or len(class_labels) == 0:
            raise ValueError("`class_labels` must be a non-empty list of integers.")

        if any(not isinstance(label, int) for label in class_labels):
            raise TypeError("`class_labels` must contain integers only.")

        sample_size = self.config.sample_size
        if height != sample_size or width != sample_size:
            raise ValueError(
                f"PixelGen JiT currently requires native resolution {sample_size}x{sample_size}, "
                f"but got {height}x{width}."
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
        Prepare initial noise for class-conditional sampling.

        Args:
            batch_size (`int`):
                Number of images to generate.
            num_channels_latents (`int`):
                Number of channels in the image tensor.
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
        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device=device, dtype=dtype)
        return latents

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

    def decode_latents(self, latents: torch.Tensor) -> np.ndarray:
        r"""
        Decode model outputs to a float32 numpy array in `[0, 1]`.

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

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        class_labels: list[int],
        height: int | None = None,
        width: int | None = None,
        guidance_scale: float = 2.25,
        generator: torch.Generator | list[torch.Generator] | None = None,
        num_inference_steps: int = 50,
        output_type: str | None = "pil",
        return_dict: bool = True,
        latents: torch.Tensor | None = None,
        eta: float = 0.0,
        callback_on_step_end: Callable[..., Any] | PipelineCallback | MultiPipelineCallbacks | None = None,
        **kwargs,
    ) -> ImagePipelineOutput | tuple:
        r"""
        Generate class-conditional images.

        Args:
            class_labels (`list[int]`):
                ImageNet class ids for the images to generate.
            height (`int`, *optional*, defaults to `self.config.sample_size`):
                Height of the generated image in pixels.
            width (`int`, *optional*, defaults to `self.config.sample_size`):
                Width of the generated image in pixels.
            guidance_scale (`float`, *optional*, defaults to `2.25`):
                Classifier-free guidance scale.
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Random generator for deterministic sampling.
            num_inference_steps (`int`, *optional*, defaults to `50`):
                Number of flow-matching solver steps.
            output_type (`str`, *optional*, defaults to `"pil"`):
                Output format. Choose `"pil"`, `"np"`, or `"latent"`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return an [`ImagePipelineOutput`].
            latents (`torch.Tensor`, *optional*):
                Optional pre-generated initial noise.
            eta (`float`, *optional*, defaults to `0.0`):
                Compatibility argument for scheduler-style APIs.
            callback_on_step_end (`Callable`, `PipelineCallback`, or `MultiPipelineCallbacks`, *optional*):
                Callback executed at the end of each denoising step.

        Examples:

        Returns:
            [`~pipelines.ImagePipelineOutput`] or `tuple`:
                Generated images.
        """
        if height is None:
            height = self.config.sample_size
        if width is None:
            width = self.config.sample_size

        # 1. Check inputs
        self.check_inputs(class_labels, height, width)

        self._guidance_scale = guidance_scale
        self._interrupt = False
        batch_size = len(class_labels)
        device = self._execution_device

        # 2. Define call parameters
        self.sampler.num_steps = num_inference_steps
        self.sampler.guidance = guidance_scale

        # 3. Encode class labels
        condition, uncondition = self.conditioner(class_labels, {})

        # 4. Prepare timesteps
        _ = self.sampler.timesteps

        # 5. Prepare latent variables
        latents = self.prepare_latents(
            batch_size,
            self.transformer.in_channels,
            height,
            width,
            condition.dtype if isinstance(condition, torch.Tensor) else torch.float32,
            device,
            generator,
            latents,
        )

        # 6. Prepare extra step kwargs
        _ = self.prepare_extra_step_kwargs(generator, eta)

        # 7. Run denoising loop
        samples = self.sampler(self.transformer, latents, condition, uncondition)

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
            return (images,)

        return ImagePipelineOutput(images=images)
