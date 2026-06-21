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
from typing import Any

from diffusers.utils import BaseOutput


@dataclass
class PixelGenPipelineOutput(BaseOutput):
    r"""
    Output class for PixelGen pipelines.

    Args:
        images (`list` of `PIL.Image.Image` or `np.ndarray`):
            Generated images.
        trajectories (`list` of `str`, *optional*):
            Paths to trajectory GIF files when trajectory rendering is enabled.
    """

    images: list[Any]
    trajectories: list[str] | None = None
