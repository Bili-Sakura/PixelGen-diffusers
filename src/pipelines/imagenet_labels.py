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

import json
import urllib.request
from pathlib import Path

IMAGENET_CLASSES_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"


def load_imagenet_id2label(cache_path: str | Path | None = None) -> dict[int, str]:
    r"""
    Load the ImageNet-1k id-to-label mapping used by class-conditional PixelGen pipelines.

    Args:
        cache_path (`str` or `Path`, *optional*):
            Optional local cache path. When provided and the file exists, labels are loaded from disk.

    Returns:
        `dict[int, str]`: Mapping from class id to label string.
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as file:
                raw = json.load(file)
            return {int(key): value for key, value in raw.items()}

    response = urllib.request.urlopen(IMAGENET_CLASSES_URL, timeout=30)
    labels = [line.strip() for line in response.read().decode("utf-8").splitlines() if line.strip()]
    id2label = {index: label for index, label in enumerate(labels)}

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as file:
            json.dump({str(key): value for key, value in id2label.items()}, file)

    return id2label


def build_label_lookup(id2label: dict[int, str] | None) -> dict[str, int]:
    r"""
    Build a label-string to class-id lookup from an ImageNet id2label mapping.

    Args:
        id2label (`dict[int, str]`, *optional*):
            ImageNet id-to-label mapping. When `None`, an empty lookup is returned.

    Returns:
        `dict[str, int]`: Sorted label-string to class-id mapping.
    """
    labels: dict[str, int] = {}
    if id2label is None:
        return labels

    for key, value in id2label.items():
        for label in value.split(","):
            labels[label.strip()] = int(key)
    return dict(sorted(labels.items()))
