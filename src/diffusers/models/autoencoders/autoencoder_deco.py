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

from dataclasses import dataclass
from typing import Union

import torch

from diffusers.dependency import BaseOutput, ConfigMixin, ModelMixin, register_to_config


@dataclass
class DeCoAutoencoderOutput(BaseOutput):
  sample: torch.Tensor


class DeCoPixelAutoencoder(ModelMixin, ConfigMixin):
    r"""
    Pass-through pixel autoencoder used by DeCo / PixelGen models.

    Args:
        scale (`float`, *optional*, defaults to 1.0):
            Output scaling factor applied during decode.
        shift (`float`, *optional*, defaults to 0.0):
            Output shift applied during encode/decode.
    """

    config_name = "config.json"

    @register_to_config
    def __init__(self, scale: float = 1.0, shift: float = 0.0) -> None:
        super().__init__()

    def encode(self, sample: torch.Tensor) -> DeCoAutoencoderOutput:
        latents = sample / float(self.config.scale) + float(self.config.shift)
        return DeCoAutoencoderOutput(sample=latents)

    def decode(self, latents: torch.Tensor) -> DeCoAutoencoderOutput:
        sample = (latents - float(self.config.shift)) * float(self.config.scale)
        return DeCoAutoencoderOutput(sample=sample)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.decode(sample).sample
