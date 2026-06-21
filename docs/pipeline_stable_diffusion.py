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

"""
Reference template for text-conditioned (Stable Diffusion-style) custom pipelines.

Use this file as the baseline when implementing text-conditioned DeCo / PixelGen pipelines.
The production implementation lives in `src/diffusers/pipelines/deco/pipeline_deco.py`.
"""

from __future__ import annotations

# This module is a documentation template only. Import the production pipeline from:
#   from diffusers import DeCoPipeline
