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

import logging
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def instantiate_class(config: dict[str, Any]):
    r"""
    Instantiate a class from a Lightning-style config dict.

    Args:
        config (`dict`):
            Config dictionary with `class_path` and optional `init_args`.

    Returns:
        Instantiated object.
    """
    kwargs = config.get("init_args", {})
    class_module, class_name = config["class_path"].rsplit(".", 1)
    module = __import__(class_module, fromlist=[class_name])
    args_class = getattr(module, class_name)
    return args_class(**kwargs)


def load_ema_denoiser_weights(denoiser: torch.nn.Module, checkpoint_path: str | Path, prefix: str = "ema_denoiser.") -> torch.nn.Module:
    r"""
    Load EMA denoiser weights from a Lightning checkpoint.

    Args:
        denoiser (`torch.nn.Module`):
            Denoiser module whose state dict will be updated in place.
        checkpoint_path (`str` or `Path`):
            Path to the Lightning checkpoint file.
        prefix (`str`, *optional*, defaults to `"ema_denoiser."`):
            Prefix used for denoiser keys inside the checkpoint state dict.

    Returns:
        `torch.nn.Module`: The denoiser with loaded weights.
    """
    weight_dict = torch.load(checkpoint_path, map_location="cpu")
    for key, value in denoiser.state_dict().items():
        checkpoint_key = prefix + key
        if checkpoint_key not in weight_dict["state_dict"]:
            logger.warning("Failed to copy %s to denoiser weight: key missing", checkpoint_key)
            continue
        try:
            value.copy_(weight_dict["state_dict"][checkpoint_key])
        except Exception:
            logger.warning("Failed to copy %s to denoiser weight", checkpoint_key)
    return denoiser


def build_components_from_config(config_path: str | Path) -> dict[str, Any]:
    r"""
    Build VAE, denoiser, and conditioner components from a YAML config.

    Args:
        config_path (`str` or `Path`):
            Path to the training/inference YAML config.

    Returns:
        `dict`: Dictionary with `vae`, `denoiser`, `conditioner`, and `config`.
    """
    config = OmegaConf.load(config_path)
    return {
        "vae": instantiate_class(config.model.vae),
        "denoiser": instantiate_class(config.model.denoiser),
        "conditioner": instantiate_class(config.model.conditioner),
        "config": config,
    }
