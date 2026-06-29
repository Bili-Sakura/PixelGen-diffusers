from __future__ import annotations

from typing import List, Optional, Tuple, Union

import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor
from transformers import Qwen2Tokenizer, Qwen3Model

from ...models.transformers.transformer_jit_t2i import JiTTransformer2DT2IModel
from ...schedulers.scheduling_pixelgen import PixelGenScheduler


class PixelGenT2IPipeline(DiffusionPipeline):
    model_cpu_offload_seq = "text_encoder->transformer"

    def __init__(
        self,
        transformer: JiTTransformer2DT2IModel,
        text_encoder: Qwen3Model,
        tokenizer: Qwen2Tokenizer,
        scheduler: PixelGenScheduler | None = None,
    ):
        super().__init__()
        self.register_modules(
            transformer=transformer,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler or PixelGenScheduler(solver="adam_lm"),
        )

    @classmethod
    def from_pixelgen_checkpoint(
        cls,
        checkpoint_path: str,
        text_encoder_path: str = "Qwen/Qwen3-1.7B",
        model_type: str = "PixelGen-XXL/16-T2I",
        **scheduler_kwargs,
    ) -> "PixelGenT2IPipeline":
        transformer, _ = JiTTransformer2DT2IModel.from_pixelgen_checkpoint(
            checkpoint_path, model_type=model_type
        )
        tokenizer = Qwen2Tokenizer.from_pretrained(text_encoder_path)
        text_encoder = Qwen3Model.from_pretrained(text_encoder_path)
        return cls(
            transformer=transformer,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=PixelGenScheduler(solver="adam_lm", **scheduler_kwargs),
        )

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Union[str, List[str], None] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = device or self._execution_device
        dtype = dtype or self.text_encoder.dtype

        if isinstance(prompt, str):
            prompt = [prompt]
        if negative_prompt is None:
            negative_prompt = [""] * len(prompt)
        elif isinstance(negative_prompt, str):
            negative_prompt = [negative_prompt] * len(prompt)

        max_length = self.transformer.config.text_max_length
        text_embed_dim = self.transformer.config.text_embed_dim

        def _encode(texts):
            tokenized = self.tokenizer(
                texts, truncation=True, max_length=max_length, padding="max_length", return_tensors="pt"
            )
            input_ids = tokenized.input_ids.to(device)
            attention_mask = tokenized.attention_mask.to(device)
            hidden = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)[0]
            if hidden.shape[2] < text_embed_dim:
                pad = torch.zeros(hidden.shape[0], hidden.shape[1], text_embed_dim - hidden.shape[2], device=device, dtype=hidden.dtype)
                hidden = torch.cat([hidden, pad], dim=-1)
            elif hidden.shape[2] > text_embed_dim:
                hidden = hidden[:, :, :text_embed_dim]
            return hidden.to(dtype=dtype)

        return _encode(prompt), _encode(negative_prompt)

    def _predict_velocity(
        self,
        z_value: torch.Tensor,
        t: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        uncond_hidden_states: torch.Tensor,
        do_classifier_free_guidance: bool,
        guidance_scale: float,
        guidance_interval_min: float,
        guidance_interval_max: float,
        scale_h: float,
        scale_w: float,
    ) -> torch.Tensor:
        if do_classifier_free_guidance:
            z_in = torch.cat([z_value, z_value], dim=0)
            hidden = torch.cat([uncond_hidden_states, encoder_hidden_states], dim=0)
        else:
            z_in = z_value
            hidden = encoder_hidden_states

        t = t.to(device=z_value.device, dtype=torch.float64)
        t_batch = t.flatten().expand(z_in.shape[0]).to(dtype=z_in.dtype)
        x_pred = self.transformer(
            z_in, timestep=t_batch, encoder_hidden_states=hidden, scale_h=scale_h, scale_w=scale_w
        ).sample
        v = self.scheduler.velocity_from_prediction(z_in, x_pred, t)

        if not do_classifier_free_guidance:
            return v

        v_uncond, v_cond = v.chunk(2, dim=0)
        interval_mask = (t > guidance_interval_min) & (t < guidance_interval_max)
        scale = torch.where(
            interval_mask,
            torch.tensor(guidance_scale, device=z_value.device, dtype=z_value.dtype),
            torch.tensor(1.0, device=z_value.device, dtype=z_value.dtype),
        )
        return v_uncond + scale * (v_cond - v_uncond)

    def _run_adam_lm_sampler(
        self,
        latents: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        uncond_hidden_states: torch.Tensor,
        num_inference_steps: int,
        do_classifier_free_guidance: bool,
        guidance_scale: float,
        guidance_interval_min: float,
        guidance_interval_max: float,
        timeshift: float,
        adam_lm_order: int,
        scale_h: float,
        scale_w: float,
    ) -> torch.Tensor:
        device = latents.device
        self.scheduler.set_timesteps(
            num_inference_steps,
            device=device,
            solver="adam_lm",
            timeshift=timeshift,
            adam_lm_order=adam_lm_order,
        )
        batch_size = latents.shape[0]
        t_cur = torch.zeros(batch_size, device=device, dtype=torch.float64)
        velocity_history: list[torch.Tensor] = []

        for i in self.progress_bar(range(num_inference_steps)):
            v = self._predict_velocity(
                latents, t_cur, encoder_hidden_states, uncond_hidden_states,
                do_classifier_free_guidance, guidance_scale,
                guidance_interval_min, guidance_interval_max,
                scale_h, scale_w,
            )
            velocity_history.append(v)
            latents = self.scheduler.apply_adam_lm_step(latents, velocity_history, i)
            t_cur = t_cur + self.scheduler.timedeltas[i].to(dtype=torch.float64)

        return latents

    @torch.inference_mode()
    def __call__(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Union[str, List[str], None] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        guidance_scale: float = 4.0,
        guidance_interval_min: float = 0.0,
        guidance_interval_max: float = 1.0,
        num_inference_steps: int = 25,
        timeshift: Optional[float] = None,
        adam_lm_order: Optional[int] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
    ) -> Union[ImagePipelineOutput, Tuple]:
        if isinstance(prompt, str):
            prompt = [prompt]

        height = height or self.transformer.config.sample_size
        width = width or self.transformer.config.sample_size
        height = height // 32 * 32
        width = width // 32 * 32
        scale_h = height / self.transformer.config.sample_size
        scale_w = width / self.transformer.config.sample_size
        shift = timeshift if timeshift is not None else self.scheduler.config.timeshift
        order = adam_lm_order if adam_lm_order is not None else self.scheduler.config.adam_lm_order

        cond, uncond = self.encode_prompt(prompt, negative_prompt)
        do_cfg = guidance_scale > 1.0
        batch_size = len(prompt)

        latents = randn_tensor(
            shape=(batch_size, self.transformer.config.in_channels, height, width),
            generator=generator,
            device=self._execution_device,
            dtype=self.transformer.dtype,
        )

        latents = self._run_adam_lm_sampler(
            latents, cond, uncond,
            num_inference_steps, do_cfg, guidance_scale,
            guidance_interval_min, guidance_interval_max,
            shift, order, scale_h, scale_w,
        )

        images_pt = ((latents.float().clamp(-1, 1) + 1.0) / 2.0).cpu()
        if output_type == "pt":
            images = images_pt
        elif output_type == "np":
            images = images_pt.permute(0, 2, 3, 1).numpy()
        else:
            images = self.numpy_to_pil(images_pt.permute(0, 2, 3, 1).numpy())

        self.maybe_free_model_hooks()
        if not return_dict:
            return (images,)
        return ImagePipelineOutput(images=images)


PixelGenT2IPipelineOutput = ImagePipelineOutput
