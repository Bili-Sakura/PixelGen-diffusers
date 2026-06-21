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
from typing import Any, Callable, Optional, Union

import numpy as np
import torch

from diffusers.dependency import (
    DiffusionPipeline,
    ImagePipelineOutput,
    VaeImageProcessor,
    logging,
    randn_tensor,
    replace_example_docstring,
)

from diffusers.models.autoencoders.autoencoder_deco import DeCoPixelAutoencoder
from diffusers.models.transformers import DeCoTransformer2DModel
from diffusers.schedulers import DeCoFlowMatchEulerDiscreteScheduler

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

EXAMPLE_DOC_STRING = r"""
    Examples:
        ```py
        >>> from pathlib import Path
        >>> import torch
        >>> from diffusers import DeCoPipeline

        >>> # Local one-stop custom pipeline loading
        >>> model_dir = Path("/path/to/deco-diffusers/deco-xl-c2i")
        >>> dtype = torch.float16
        >>> pipe = DeCoPipeline.from_pretrained(
        ...     str(model_dir),
        ...     local_files_only=True,
        ...     custom_pipeline=str(model_dir / "pipeline.py"),
        ...     trust_remote_code=True,
        ...     torch_dtype=dtype,
        ... )
        >>> pipe = pipe.to("cuda")

        >>> # Hugging Face Hub style model id: UserID/RepoID
        >>> # pipe = DeCoPipeline.from_pretrained("Bili-Sakura/deco-xl-diffusers", torch_dtype=dtype)

        >>> generator = torch.manual_seed(33)
        >>> output = pipe(
        ...     class_labels=[207],
        ...     num_inference_steps=50,
        ...     guidance_scale=4.0,
        ...     generator=generator,
        ... )
        >>> image = output.images[0]
        ```
"""


def retrieve_timesteps(
    scheduler: DeCoFlowMatchEulerDiscreteScheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[list[int]] = None,
    sigmas: Optional[list[float]] = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, int]:
    r"""
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call.

    Args:
        scheduler (`DeCoFlowMatchEulerDiscreteScheduler`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`, *optional*):
            The number of diffusion steps used when generating samples. If used, `timesteps` must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved. If `None`, the timesteps are not moved.
        timesteps (`list[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler.
        sigmas (`list[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler.
        **kwargs:
            Additional keyword arguments passed to `scheduler.set_timesteps`.

    Returns:
        `tuple[torch.Tensor, int]`: A tuple of the timestep schedule and the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values.")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__.__name__}'s `set_timesteps` does not support custom"
                " timestep schedules."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps_tensor = scheduler.timesteps
        num_inference_steps = len(timesteps_tensor)
    elif sigmas is not None:
        accepts_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__.__name__}'s `set_timesteps` does not support custom"
                " sigma schedules."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps_tensor = scheduler.timesteps
        num_inference_steps = len(timesteps_tensor)
    else:
        if num_inference_steps is None:
            raise ValueError("Either `num_inference_steps` or `timesteps`/`sigmas` must be provided.")
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps_tensor = scheduler.timesteps
    return timesteps_tensor, num_inference_steps


class DeCoPipeline(DiffusionPipeline):
    r"""
    Pipeline for pixel-space image generation with DeCo / PixelGen flow-matching transformers.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods
    implemented for all pipelines (downloading, saving, running on a particular device, etc.).

    Args:
        transformer ([`DeCoTransformer2DModel`]):
            A class- or text-conditioned transformer that predicts flow-matching velocities in pixel space.
        scheduler ([`DeCoFlowMatchEulerDiscreteScheduler`]):
            A flow-matching Euler scheduler used to integrate denoising steps.
        vae ([`DeCoPixelAutoencoder`], *optional*):
            A pass-through pixel autoencoder. When omitted, the pipeline operates directly on RGB tensors.
        id2label (`dict[int, str]`, *optional*):
            ImageNet class id to label mapping used by [`~DeCoPipeline.get_label_ids`].
    """

    model_cpu_offload_seq = "transformer->vae"
    _optional_components = ["vae", "text_encoder"]
    _callback_tensor_inputs = ["latents", "prompt_embeds", "negative_prompt_embeds", "class_labels"]

    def __init__(
        self,
        transformer: DeCoTransformer2DModel,
        scheduler: DeCoFlowMatchEulerDiscreteScheduler,
        vae: Optional[DeCoPixelAutoencoder] = None,
        text_encoder: Any = None,
        id2label: Optional[dict[int, str]] = None,
    ) -> None:
        super().__init__()
        self.register_modules(
            transformer=transformer,
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
        )

        self.labels: dict[str, int] = {}
        if id2label is not None:
            for key, value in id2label.items():
                for label in value.split(","):
                    self.labels[label.lstrip().rstrip()] = int(key)
            self.labels = dict(sorted(self.labels.items()))

        self.vae_scale_factor = 1
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)

    def get_label_ids(self, label: Union[str, list[str]]) -> list[int]:
        r"""
        Map ImageNet label strings to class ids.

        Args:
            label (`str` or `list[str]`):
                Label strings to be mapped to class ids.

        Returns:
            `list[int]`: Class ids to be processed by the pipeline.
        """
        if not isinstance(label, list):
            label = [label]

        for item in label:
            if item not in self.labels:
                raise ValueError(
                    f"{item} does not exist. Please make sure to select one of the following labels:\n{self.labels}."
                )

        return [self.labels[item] for item in label]

    def check_inputs(
        self,
        height: int,
        width: int,
        batch_size: int,
        class_labels: Optional[Union[list[int], torch.Tensor]] = None,
        prompt: Optional[Union[str, list[str]]] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt: Optional[Union[str, list[str]]] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        callback_on_step_end_tensor_inputs: Optional[list[str]] = None,
    ) -> None:
        r"""
        Validate user inputs before running the pipeline.

        Args:
            height (`int`):
                Height of the generated image in pixels.
            width (`int`):
                Width of the generated image in pixels.
            batch_size (`int`):
                Number of images to generate.
            class_labels (`list[int]` or `torch.Tensor`, *optional*):
                Class labels for class-conditioned models.
            prompt (`str` or `list[str]`, *optional*):
                Prompts for text-conditioned models.
            prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed prompt embeddings.
            negative_prompt (`str` or `list[str]`, *optional*):
                Negative prompts for classifier-free guidance.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed negative prompt embeddings.
            callback_on_step_end_tensor_inputs (`list[str]`, *optional*):
                Tensor names allowed in step-end callbacks.
        """
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        if callback_on_step_end_tensor_inputs is not None and not all(
            key in self._callback_tensor_inputs for key in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found "
                f"{[key for key in callback_on_step_end_tensor_inputs if key not in self._callback_tensor_inputs]}"
            )

        conditioning_type = self.transformer.config.conditioning_type
        if conditioning_type == "class":
            if class_labels is None:
                raise ValueError("`class_labels` must be provided for class-conditioned DeCo models.")
        else:
            if prompt is not None and prompt_embeds is not None:
                raise ValueError("Please provide either `prompt` or `prompt_embeds`, not both.")
            if prompt is None and prompt_embeds is None:
                raise ValueError("Please provide either `prompt` or `prompt_embeds` for text-conditioned models.")
            if prompt is not None and not isinstance(prompt, (str, list)):
                raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")
            if negative_prompt is not None and negative_prompt_embeds is not None:
                raise ValueError("Please provide either `negative_prompt` or `negative_prompt_embeds`, not both.")

        if prompt_embeds is not None and negative_prompt_embeds is not None:
            if prompt_embeds.shape != negative_prompt_embeds.shape:
                raise ValueError(
                    "`prompt_embeds` and `negative_prompt_embeds` must have the same shape when passed directly, but"
                    f" got {prompt_embeds.shape} != {negative_prompt_embeds.shape}."
                )

        if class_labels is not None and not isinstance(class_labels, torch.Tensor):
            if len(class_labels) not in (1, batch_size):
                raise ValueError(
                    f"`class_labels` batch size must be 1 or match `batch_size` ({batch_size}), got {len(class_labels)}."
                )

    def encode_prompt(
        self,
        prompt: Union[str, list[str]],
        device: torch.device,
        batch_size: int,
        do_classifier_free_guidance: bool,
        negative_prompt: Optional[Union[str, list[str]]] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        r"""
        Encode prompts into hidden states for text-conditioned models.

        Args:
            prompt (`str` or `list[str]`):
                Prompt(s) to encode.
            device (`torch.device`):
                Target device.
            batch_size (`int`):
                Number of images to generate.
            do_classifier_free_guidance (`bool`):
                Whether classifier-free guidance is enabled.
            negative_prompt (`str` or `list[str]`, *optional*):
                Negative prompt(s) for guidance.
            prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed prompt embeddings.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed negative prompt embeddings.

        Returns:
            `tuple[torch.Tensor, Optional[torch.Tensor]]`: Prompt and optional negative prompt embeddings.
        """
        if prompt_embeds is not None:
            prompt_embeds = prompt_embeds.to(device=device)
            if do_classifier_free_guidance and negative_prompt_embeds is None:
                negative_prompt_embeds = torch.zeros_like(prompt_embeds)
            if negative_prompt_embeds is not None:
                negative_prompt_embeds = negative_prompt_embeds.to(device=device)
            return prompt_embeds, negative_prompt_embeds

        if self.text_encoder is None:
            raise ValueError(
                "`text_encoder` is not available. Pass `prompt_embeds` directly or load a pipeline with a text encoder."
            )

        if isinstance(prompt, str):
            prompts = [prompt]
        else:
            prompts = prompt

        if len(prompts) == 1 and batch_size > 1:
            prompts = prompts * batch_size
        elif len(prompts) != batch_size:
            raise ValueError(f"Expected {batch_size} prompts, got {len(prompts)}.")

        prompt_embeds = self.text_encoder(prompts, device=device)
        negative_prompt_embeds = None
        if do_classifier_free_guidance:
            if negative_prompt is None:
                negative_prompts = [""] * batch_size
            elif isinstance(negative_prompt, str):
                negative_prompts = [negative_prompt] * batch_size
            else:
                negative_prompts = negative_prompt
            negative_prompt_embeds = self.text_encoder(negative_prompts, device=device)

        return prompt_embeds, negative_prompt_embeds

    def prepare_latents(
        self,
        batch_size: int,
        num_channels: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[Union[torch.Generator, list[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""
        Prepare initial noisy latents / pixel tensors.

        Args:
            batch_size (`int`):
                Number of images to generate.
            num_channels (`int`):
                Number of channels in the generated image.
            height (`int`):
                Image height in pixels.
            width (`int`):
                Image width in pixels.
            dtype (`torch.dtype`):
                Data type of the generated tensor.
            device (`torch.device`):
                Target device.
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Random generator for deterministic sampling.
            latents (`torch.Tensor`, *optional*):
                Pre-generated noisy tensor.

        Returns:
            `torch.Tensor`: Prepared latents with scheduler noise scaling applied.
        """
        shape = (batch_size, num_channels, height, width)
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device=device, dtype=dtype)

        latents = latents * self.scheduler.init_noise_sigma
        return latents

    def prepare_extra_step_kwargs(
        self,
        generator: Optional[Union[torch.Generator, list[torch.Generator]]],
        eta: float,
    ) -> dict[str, Any]:
        r"""
        Prepare extra keyword arguments accepted by the scheduler step function.

        Args:
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Random generator passed to schedulers that accept it.
            eta (`float`):
                DDIM eta parameter when supported by the scheduler.

        Returns:
            `dict[str, Any]`: Extra keyword arguments for `scheduler.step`.
        """
        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())
        extra_step_kwargs: dict[str, Any] = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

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

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        class_labels: Optional[Union[list[int], torch.Tensor]] = None,
        prompt: Optional[Union[str, list[str]]] = None,
        negative_prompt: Optional[Union[str, list[str]]] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        batch_size: int = 1,
        num_inference_steps: int = 50,
        timesteps: Optional[list[int]] = None,
        sigmas: Optional[list[float]] = None,
        guidance_scale: float = 4.0,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, list[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        output_type: str = "pil",
        return_dict: bool = True,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, dict[str, Any]], dict[str, Any]], Any]
        ] = None,
        callback_on_step_end_tensor_inputs: list[str] = ["latents"],
    ) -> Union[ImagePipelineOutput, tuple]:
        r"""
        Generate images with the DeCo / PixelGen flow-matching pipeline.

        Args:
            class_labels (`list[int]` or `torch.Tensor`, *optional*):
                ImageNet class labels for class-conditioned models.
            prompt (`str` or `list[str]`, *optional*):
                Text prompt(s) for text-conditioned models.
            negative_prompt (`str` or `list[str]`, *optional*):
                Negative prompt(s) used for classifier-free guidance.
            prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed prompt embeddings.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Precomputed negative prompt embeddings.
            height (`int`, *optional*):
                Height in pixels. Defaults to the transformer's native sample size.
            width (`int`, *optional*):
                Width in pixels. Defaults to the transformer's native sample size.
            batch_size (`int`, *optional*, defaults to 1):
                Number of images to generate.
            num_inference_steps (`int`, *optional*, defaults to 50):
                Number of denoising steps.
            timesteps (`list[int]`, *optional*):
                Custom timesteps for schedulers that support them.
            sigmas (`list[float]`, *optional*):
                Custom sigmas for schedulers that support them.
            guidance_scale (`float`, *optional*, defaults to 4.0):
                Classifier-free guidance scale. Guidance is enabled when `guidance_scale > 1`.
            eta (`float`, *optional*, defaults to 0.0):
                DDIM eta parameter when supported by the scheduler.
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Random generator for deterministic sampling.
            latents (`torch.Tensor`, *optional*):
                Pre-generated noisy tensor.
            output_type (`str`, *optional*, defaults to `"pil"`):
                Output format. One of `"pil"`, `"np"`, or `"latent"`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return an [`ImagePipelineOutput`].
            callback_on_step_end (`Callable`, *optional*):
                Callback executed at the end of each denoising step.
            callback_on_step_end_tensor_inputs (`list[str]`, *optional*):
                Tensor names passed to the step-end callback.

        Returns:
            [`~pipelines.pipeline_utils.ImagePipelineOutput`] or `tuple`:
                Generated image(s), either wrapped in [`ImagePipelineOutput`] or returned as a plain tuple.
        """
        conditioning_type = self.transformer.config.conditioning_type
        sample_size = getattr(self.transformer.config, "sample_size", None)
        if sample_size is None:
            sample_size = 256

        # 0. Default height and width to native model resolution
        if height is None:
            height = int(sample_size)
        if width is None:
            width = int(sample_size)

        # 1. Check inputs
        self.check_inputs(
            height=height,
            width=width,
            batch_size=batch_size,
            class_labels=class_labels,
            prompt=prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt=negative_prompt,
            negative_prompt_embeds=negative_prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
        )

        self._guidance_scale = float(guidance_scale)
        self._interrupt = False

        device = self._execution_device
        dtype = next(self.transformer.parameters()).dtype

        # 2. Define call parameters
        do_classifier_free_guidance = self.do_classifier_free_guidance

        # 3. Encode input condition
        if conditioning_type == "class":
            if not isinstance(class_labels, torch.Tensor):
                class_labels = torch.tensor(class_labels, device=device, dtype=torch.long)
            else:
                class_labels = class_labels.to(device=device, dtype=torch.long)
            if class_labels.ndim == 0:
                class_labels = class_labels[None]
            if class_labels.shape[0] == 1 and batch_size > 1:
                class_labels = class_labels.repeat(batch_size)
            elif class_labels.shape[0] != batch_size:
                raise ValueError("`class_labels` batch size must match `batch_size`.")

            if do_classifier_free_guidance:
                null_label = int(self.transformer.config.num_classes)
                uncond_labels = torch.full((batch_size,), null_label, device=device, dtype=torch.long)
        else:
            prompt_embeds, negative_prompt_embeds = self.encode_prompt(
                prompt=prompt if prompt is not None else "",
                device=device,
                batch_size=batch_size,
                do_classifier_free_guidance=do_classifier_free_guidance,
                negative_prompt=negative_prompt,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
            )
            prompt_embeds = prompt_embeds.to(device=device, dtype=dtype)
            if negative_prompt_embeds is not None:
                negative_prompt_embeds = negative_prompt_embeds.to(device=device, dtype=dtype)

        # 4. Prepare timesteps
        timesteps_tensor, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps=num_inference_steps,
            device=device,
            timesteps=timesteps,
            sigmas=sigmas,
        )
        self._num_timesteps = len(timesteps_tensor)

        # 5. Prepare latent variables
        latents = self.prepare_latents(
            batch_size=batch_size,
            num_channels=int(self.transformer.config.in_channels),
            height=height,
            width=width,
            dtype=dtype,
            device=device,
            generator=generator,
            latents=latents,
        )

        # 6. Prepare extra step kwargs
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        # 7. Denoising loop
        num_warmup_steps = max(len(timesteps_tensor) - num_inference_steps, 0)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, timestep in enumerate(timesteps_tensor[:-1]):
                if self.interrupt:
                    continue

                latent_model_input = self.scheduler.scale_model_input(latents, timestep)
                if do_classifier_free_guidance:
                    latent_model_input = torch.cat([latent_model_input, latent_model_input], dim=0)
                    timestep_input = timestep
                    if conditioning_type == "class":
                        model_output = self.transformer(
                            latent_model_input,
                            timestep_input,
                            class_labels=torch.cat([uncond_labels, class_labels], dim=0),
                        ).sample
                    else:
                        model_output = self.transformer(
                            latent_model_input,
                            timestep_input,
                            encoder_hidden_states=torch.cat([negative_prompt_embeds, prompt_embeds], dim=0),
                        ).sample
                    model_output_uncond, model_output_cond = model_output.chunk(2)
                    model_output = model_output_uncond + self.guidance_scale * (
                        model_output_cond - model_output_uncond
                    )
                else:
                    if conditioning_type == "class":
                        model_output = self.transformer(
                            latent_model_input,
                            timestep,
                            class_labels=class_labels,
                        ).sample
                    else:
                        model_output = self.transformer(
                            latent_model_input,
                            timestep,
                            encoder_hidden_states=prompt_embeds,
                        ).sample

                latents = self.scheduler.step(
                    model_output,
                    timestep,
                    latents,
                    **extra_step_kwargs,
                    return_dict=False,
                )[0]

                if callback_on_step_end is not None:
                    callback_kwargs = {
                        key: locals()[key]
                        for key in callback_on_step_end_tensor_inputs
                        if key in locals()
                    }
                    callback_outputs = callback_on_step_end(self, i, timestep, callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)
                    if conditioning_type == "text":
                        prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                        negative_prompt_embeds = callback_outputs.pop(
                            "negative_prompt_embeds", negative_prompt_embeds
                        )
                    else:
                        class_labels = callback_outputs.pop("class_labels", class_labels)

                if i == len(timesteps_tensor) - 2 or (
                    (i + 1) > num_warmup_steps and (i + 1) % max(getattr(self.scheduler, "order", 1), 1) == 0
                ):
                    progress_bar.update()

        image = latents
        if output_type != "latent" and self.vae is not None:
            image = self.vae.decode(image).sample

        if output_type == "latent":
            if not return_dict:
                return (image,)
            return ImagePipelineOutput(images=image)

        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).float().numpy()

        if output_type == "pil":
            image = self.numpy_to_pil(image)
        elif output_type == "np":
            image = image
        else:
            raise ValueError(f"`output_type` must be one of {{'pil', 'np', 'latent'}}, got {output_type}")

        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)
        return ImagePipelineOutput(images=image)
