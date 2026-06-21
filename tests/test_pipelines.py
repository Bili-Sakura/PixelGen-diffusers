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

import unittest

from src.pipelines.imagenet_labels import build_label_lookup, load_imagenet_id2label
from src.pipelines.pipeline_pixgen_dit import PixelGenDiTPipeline
from src.pipelines.pipeline_pixgen_t2i import PixelGenT2IPipeline


class PipelineGuidelineTests(unittest.TestCase):
    def test_t2i_pipeline_has_required_helpers(self) -> None:
        required = {
            "encode_prompt",
            "check_inputs",
            "prepare_latents",
            "prepare_extra_step_kwargs",
            "decode_latents",
        }
        self.assertTrue(required.issubset(set(dir(PixelGenT2IPipeline))))

    def test_dit_pipeline_has_required_helpers(self) -> None:
        required = {"get_label_ids", "check_inputs", "prepare_latents", "prepare_extra_step_kwargs", "decode_latents"}
        self.assertTrue(required.issubset(set(dir(PixelGenDiTPipeline))))

    def test_imagenet_label_lookup(self) -> None:
        id2label = load_imagenet_id2label()
        labels = build_label_lookup(id2label)
        self.assertIn("great white shark", labels)
        self.assertEqual(labels["great white shark"], 2)

    def test_get_label_ids_from_lookup(self) -> None:
        id2label = {0: "tench, Tinca tinca", 2: "great white shark, white shark, man-eater, man-eating shark, Carcharodon carcharias"}
        labels = build_label_lookup(id2label)
        self.assertEqual(labels["white shark"], 2)


if __name__ == "__main__":
    unittest.main()
