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

from typing import Optional, Union

import torch

from diffusers.dependency import ConfigMixin, SchedulerMixin, SchedulerOutput, register_to_config


def _shift_respace_fn(t: torch.Tensor, shift: float = 1.0) -> torch.Tensor:
    return t / (t + (1 - t) * shift)


class DeCoFlowMatchEulerDiscreteScheduler(SchedulerMixin, ConfigMixin):
    r"""
    Euler flow-matching scheduler used by DeCo / PixelGen pixel diffusion models.

    Args:
        num_train_timesteps (`int`, *optional*, defaults to 1000):
            Number of diffusion steps used to train the model.
        shift (`float`, *optional*, defaults to 1.0):
            Timestep shift applied during inference respace.
        last_step (`float`, *optional*):
            Size of the final integration step. Defaults to `1 / num_inference_steps`.
        prediction_type (`str`, *optional*, defaults to `"v_prediction"`):
            Prediction type expected from the model.
    """

    config_name = "scheduler_config.json"
    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
        last_step: Optional[float] = None,
        prediction_type: str = "v_prediction",
    ) -> None:
        self.timesteps = torch.tensor([], dtype=torch.float32)
        self.num_inference_steps: Optional[int] = None
        self._step_index: int = 0

    @property
    def init_noise_sigma(self) -> float:
        return 1.0

    def set_timesteps(
        self,
        num_inference_steps: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        timesteps: Optional[list[int]] = None,
        sigmas: Optional[list[float]] = None,
    ) -> None:
        r"""
        Set the discrete inference schedule.

        Args:
            num_inference_steps (`int`, *optional*):
                Number of denoising steps.
            device (`str` or `torch.device`, *optional*):
                Device on which to place the schedule.
            timesteps (`list[int]`, *optional*):
                Custom timesteps in `[0, 1]` space when supported.
            sigmas (`list[float]`, *optional*):
                Custom sigmas in `[0, 1]` space when supported.
        """
        if timesteps is not None:
            schedule = torch.tensor(timesteps, dtype=torch.float32)
            self.num_inference_steps = len(schedule) - 1
        elif sigmas is not None:
            schedule = torch.tensor(sigmas, dtype=torch.float32)
            self.num_inference_steps = len(schedule) - 1
        else:
            if num_inference_steps is None or num_inference_steps <= 0:
                raise ValueError("num_inference_steps must be > 0")
            self.num_inference_steps = int(num_inference_steps)
            last_step = self.config.last_step
            if last_step is None:
                last_step = 1.0 / float(self.num_inference_steps)
            base_timesteps = torch.linspace(0.0, 1.0 - float(last_step), self.num_inference_steps, dtype=torch.float32)
            schedule = torch.cat([base_timesteps, torch.tensor([1.0], dtype=torch.float32)], dim=0)
            schedule = _shift_respace_fn(schedule, shift=float(self.config.shift))

        if device is not None:
            schedule = schedule.to(device)

        self.timesteps = schedule
        self._step_index = 0

    def scale_model_input(self, sample: torch.Tensor, timestep: Optional[torch.Tensor] = None) -> torch.Tensor:
        return sample

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[torch.Tensor, float],
        sample: torch.Tensor,
        return_dict: bool = True,
    ) -> Union[SchedulerOutput, tuple[torch.Tensor]]:
        r"""
        Perform one Euler integration step.

        Args:
            model_output (`torch.Tensor`):
                Model velocity prediction.
            timestep (`torch.Tensor` or `float`):
                Current timestep.
            sample (`torch.Tensor`):
                Current sample.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`SchedulerOutput`].

        Returns:
            [`SchedulerOutput`] or `tuple`: Updated sample.
        """
        if self.num_inference_steps is None or self.timesteps.numel() == 0:
            raise ValueError("Call set_timesteps before step")

        step_index = min(self._step_index, len(self.timesteps) - 2)
        dt = (self.timesteps[step_index + 1] - self.timesteps[step_index]).to(device=sample.device, dtype=sample.dtype)
        prev_sample = sample + model_output * dt
        self._step_index += 1

        if not return_dict:
            return (prev_sample,)
        return SchedulerOutput(prev_sample=prev_sample)

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.ndim == 0:
            timesteps = timesteps[None]
        t = timesteps.to(device=original_samples.device, dtype=original_samples.dtype).view(-1, 1, 1, 1)
        return t * original_samples + (1.0 - t) * noise
