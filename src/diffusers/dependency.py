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

"""Import Hugging Face diffusers primitives with fallbacks for local src/ testing."""

from __future__ import annotations

import contextlib
from typing import Any, Callable, Iterator

import torch.nn as nn

try:
    from diffusers.configuration_utils import ConfigMixin, register_to_config
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.models.modeling_utils import ModelMixin
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput
    from diffusers.schedulers.scheduling_utils import SchedulerMixin, SchedulerOutput
    from diffusers.utils import BaseOutput, logging, replace_example_docstring
    from diffusers.utils.torch_utils import randn_tensor
except Exception:  # pragma: no cover
    class BaseOutput(dict):
        def __post_init__(self):
            self.update(self.__dict__)

    class _Config(dict):
        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError as error:
                raise AttributeError(key) from error

    class ConfigMixin:
        config_name = "config.json"

    class ModelMixin(nn.Module):
        pass

    class SchedulerMixin:
        order = 1

    class SchedulerOutput:
        def __init__(self, prev_sample):
            self.prev_sample = prev_sample

    class _NullProgressBar:
        def __init__(self, total: int = 0):
            self.total = total

        def update(self, n: int = 1) -> None:
            return None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class DiffusionPipeline:
        def register_modules(self, **kwargs):
            for name, module in kwargs.items():
                setattr(self, name, module)

        @property
        def _execution_device(self):
            for module in self.__dict__.values():
                if hasattr(module, "parameters"):
                    try:
                        return next(module.parameters()).device
                    except StopIteration:
                        continue
            return "cpu"

        def progress_bar(self, total: int = 0) -> _NullProgressBar:
            return _NullProgressBar(total=total)

        def numpy_to_pil(self, images):
            from PIL import Image

            if images.ndim == 3:
                images = images[None, ...]
            return [Image.fromarray((image * 255).round().astype("uint8")) for image in images]

        def maybe_free_model_hooks(self):
            pass

    class ImagePipelineOutput:
        def __init__(self, images):
            self.images = images

    class VaeImageProcessor:
        def __init__(self, vae_scale_factor: int = 1):
            self.vae_scale_factor = vae_scale_factor

        def postprocess(self, image, output_type: str = "pil"):
            return image

    def randn_tensor(shape, generator=None, device=None, dtype=None):
        import torch

        return torch.randn(shape, generator=generator, device=device, dtype=dtype)

    class _Logger:
        def warning(self, msg: str, *args: Any) -> None:
            print(msg % args if args else msg)

    class _LoggingModule:
        @staticmethod
        def get_logger(name: str) -> _Logger:
            return _Logger()

    logging = _LoggingModule()

    def replace_example_docstring(example_docstring: str) -> Callable:
        def decorator(fn: Callable) -> Callable:
            fn.__doc__ = (fn.__doc__ or "") + example_docstring
            return fn

        return decorator

    def register_to_config(init):
        def wrapper(self, *args, **kwargs):
            import inspect

            signature = inspect.signature(init)
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            self.config = _Config({key: value for key, value in bound.arguments.items() if key != "self"})
            return init(self, *args, **kwargs)

        return wrapper
