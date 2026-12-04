# Copyright (c) 2026 LightSeek Foundation
# Copyright (c) 2026 UnieAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""CPU tests for the Qwen-Image-Edit family: detection and request parsing."""

from __future__ import annotations

import json

import pytest

from tokenspeed.runtime.diffusion.family import detect_diffusion_family
from tokenspeed.runtime.entrypoints.qwen_image_http import request_from_fields


def test_qwen_image_edit_checkpoint_is_its_own_family(tmp_path):
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "QwenImageEditPlusPipeline"})
    )
    assert detect_diffusion_family(str(tmp_path)) == "qwenimage"


def test_request_defaults_follow_the_model_card():
    req = request_from_fields({"prompt": "<sks> back view eye-level shot"}, [b"x"])
    assert (req.width, req.height, req.seed) == (None, None, None)
    assert req.num_inference_steps == 40
    assert req.true_cfg_scale == 4.0
    assert req.negative_prompt == " "
    assert req.output_format == "png"


def test_request_fields_are_parsed_and_validated():
    req = request_from_fields(
        {
            "prompt": "p",
            "size": "1024x768",
            "seed": "7",
            "num_inference_steps": "8",
            "true_cfg_scale": "1.0",
            "negative_prompt": "",
            "output_format": "JPG",
        },
        [b"a", b"b"],
    )
    assert (req.width, req.height, req.seed) == (1024, 768, 7)
    assert (req.num_inference_steps, req.true_cfg_scale) == (8, 1.0)
    assert req.negative_prompt == "" and req.output_format == "jpeg"
    assert req.images == [b"a", b"b"]
    for fields, images in (
        ({"prompt": "p"}, []),
        ({"prompt": "p"}, [b"x"] * 4),
        ({"prompt": " "}, [b"x"]),
        ({"prompt": "p", "size": "1000x1000"}, [b"x"]),
        ({"prompt": "p", "n": "2"}, [b"x"]),
        ({"prompt": "p", "guidance": "3"}, [b"x"]),
        ({"prompt": "p", "num_inference_steps": "0"}, [b"x"]),
    ):
        with pytest.raises(ValueError):
            request_from_fields(fields, images)
