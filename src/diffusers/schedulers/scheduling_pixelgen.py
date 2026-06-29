from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from diffusers.utils import BaseOutput

from ..utils.lagrange import lagrange_preint


@dataclass
class PixelGenSchedulerOutput(BaseOutput):
    prev_sample: torch.Tensor


def shift_respace_fn(t: torch.Tensor, shift: float = 1.0) -> torch.Tensor:
    return t / (t + (1 - t) * shift)


class PixelGenScheduler(SchedulerMixin, ConfigMixin):
    """Flow-matching scheduler for PixelGen with Euler, Heun, and Adam-LM solvers."""

    order = 2

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        t_eps: float = 5e-2,
        solver: str = "heun",
        timeshift: float = 1.0,
        adam_lm_order: int = 2,
        last_step: float | None = None,
    ):
        del num_train_timesteps
        if solver not in {"heun", "euler", "adam_lm"}:
            raise ValueError("solver must be one of: 'heun', 'euler', 'adam_lm'.")
        self.timesteps: Optional[torch.Tensor] = None
        self.timedeltas: Optional[torch.Tensor] = None
        self.sigmas: Optional[List[float]] = None
        self.num_inference_steps: Optional[int] = None
        self._step_index: Optional[int] = None
        self.solver_coeffs: Optional[list] = None
        self._last_step = last_step

    @property
    def init_noise_sigma(self) -> float:
        return 1.0

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Union[str, torch.device, None] = None,
        solver: Optional[str] = None,
        timeshift: Optional[float] = None,
        adam_lm_order: Optional[int] = None,
    ) -> None:
        if num_inference_steps < 2:
            raise ValueError("num_inference_steps must be >= 2.")

        if solver is not None:
            self.register_to_config(solver=solver)
        if timeshift is not None:
            self.register_to_config(timeshift=timeshift)
        if adam_lm_order is not None:
            self.register_to_config(adam_lm_order=adam_lm_order)

        last_step = self._last_step
        if last_step is None:
            last_step = 1.0 / num_inference_steps

        self.num_inference_steps = num_inference_steps
        timesteps = torch.linspace(0.0, 1.0 - last_step, num_inference_steps, device=device, dtype=torch.float64)
        timesteps = torch.cat([timesteps, torch.tensor([1.0], device=device, dtype=torch.float64)], dim=0)
        self.timesteps = shift_respace_fn(timesteps, self.config.timeshift)
        self.timedeltas = self.timesteps[1:] - self.timesteps[:-1]
        sigma_grid = torch.linspace(0.0, 1.0, num_inference_steps, device=device, dtype=torch.float64)
        self.sigmas = (1.0 - sigma_grid).tolist()
        self._step_index = 0

        if self.config.solver == "adam_lm":
            self._reparameterize_coeffs()

    def _reparameterize_coeffs(self) -> None:
        solver_coeffs = [[] for _ in range(self.num_inference_steps)]
        for i in range(self.num_inference_steps):
            pre_vs = [1.0] * (i + 1)
            pre_ts = self.timesteps[: i + 1]
            int_t_start = self.timesteps[i]
            int_t_end = self.timesteps[i + 1]
            order = min(self.config.adam_lm_order, i + 1)
            _, coeffs = lagrange_preint(order, pre_vs, pre_ts.tolist(), float(int_t_start), float(int_t_end))
            solver_coeffs[i] = coeffs
        self.solver_coeffs = solver_coeffs

    def scale_model_input(self, sample: torch.Tensor, timestep: Union[float, torch.Tensor]) -> torch.Tensor:
        del timestep
        return sample

    def _resolve_step_index(self, timestep: Union[float, torch.Tensor, None]) -> int:
        if self._step_index is not None:
            return self._step_index
        if self.timesteps is None:
            raise ValueError("Call `set_timesteps` before `step`.")
        if timestep is None:
            return 0
        t_value = float(timestep) if not isinstance(timestep, torch.Tensor) else float(timestep.flatten()[0])
        matches = (self.timesteps - t_value).abs() < 1e-6
        if matches.any():
            return int(matches.nonzero(as_tuple=False)[0].item())
        return 0

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[float, torch.Tensor, None],
        sample: torch.Tensor,
        model_output_next: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Union[PixelGenSchedulerOutput, Tuple[torch.Tensor]]:
        if self.timesteps is None:
            raise ValueError("Call `set_timesteps` before `step`.")

        step_index = self._resolve_step_index(timestep)
        if step_index >= len(self.timesteps) - 1:
            raise ValueError("Scheduler has already reached the final timestep.")

        t = self.timesteps[step_index]
        t_next = self.timesteps[step_index + 1]
        dt = (t_next - t).to(dtype=sample.dtype)

        if self.config.solver == "heun" and model_output_next is not None:
            prev_sample = sample + dt * 0.5 * (model_output + model_output_next)
        else:
            prev_sample = sample + dt * model_output

        self._step_index = step_index + 1

        if not return_dict:
            return (prev_sample,)
        return PixelGenSchedulerOutput(prev_sample=prev_sample)

    def velocity_from_prediction(
        self,
        sample: torch.Tensor,
        x_pred: torch.Tensor,
        timestep: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        t = torch.as_tensor(timestep, device=sample.device, dtype=torch.float64)
        while t.ndim < sample.ndim:
            t = t.unsqueeze(-1)
        denom = (1.0 - t).clamp_min(self.config.t_eps)
        velocity = (x_pred.to(torch.float64) - sample.to(torch.float64)) / denom
        return velocity.to(dtype=sample.dtype)

    def apply_adam_lm_step(
        self,
        sample: torch.Tensor,
        velocity_history: list[torch.Tensor],
        step_index: int,
    ) -> torch.Tensor:
        if self.solver_coeffs is None:
            raise ValueError("Adam-LM coefficients not initialized. Call set_timesteps with solver='adam_lm'.")
        coeffs = self.solver_coeffs[step_index]
        order = len(coeffs)
        v = torch.zeros_like(sample, dtype=torch.float64)
        for j, coeff in enumerate(coeffs):
            v = v + coeff * velocity_history[-order:][j].to(torch.float64)
        dt = self.timedeltas[step_index].to(device=sample.device, dtype=torch.float64)
        return (sample.to(torch.float64) + dt * v).to(dtype=sample.dtype)
