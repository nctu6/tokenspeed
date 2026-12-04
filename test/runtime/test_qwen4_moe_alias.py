# Copyright (c) 2026 LightSeek Foundation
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

"""Released ``qwen4_moe`` checkpoints load as Qwen4-Exp."""

from __future__ import annotations

import json
from pathlib import Path

from tokenspeed.runtime.configs.model_config import is_qwen4_exp
from tokenspeed.runtime.configs.qwen4_exp_config import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
)
from tokenspeed.runtime.utils.hf_transformers_utils import get_config


def _write_config(model_dir: Path, raw_config: dict) -> None:
    (model_dir / "config.json").write_text(json.dumps(raw_config), encoding="utf-8")


def test_released_multimodal_checkpoint_loads_as_qwen4_exp(tmp_path):
    _write_config(
        tmp_path,
        {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {"model_type": "qwen4_moe_text", "hc_count": 4},
            "vision_config": {"model_type": "qwen4_moe_vision"},
        },
    )
    config = get_config(str(tmp_path), trust_remote_code=False)
    draft = get_config(
        str(tmp_path),
        trust_remote_code=False,
        is_draft_worker=True,
        speculative_algorithm="MTP",
    )

    assert isinstance(config, Qwen4ExpConfig)
    assert isinstance(config.text_config, Qwen4ExpTextConfig)
    assert config.model_type == "qwen4_exp"
    assert config.text_config.model_type == "qwen4_exp_text"
    assert config.architectures == ["Qwen4ExpForConditionalGeneration"]
    assert is_qwen4_exp(config)
    assert draft.architectures == ["Qwen4ExpForCausalLMNextN"]


def test_released_text_checkpoint_loads_as_qwen4_exp(tmp_path):
    _write_config(
        tmp_path,
        {
            "model_type": "qwen4_moe_text",
            "architectures": ["Qwen4MoeForCausalLM"],
            "hc_count": 4,
        },
    )
    config = get_config(str(tmp_path), trust_remote_code=False)

    assert isinstance(config, Qwen4ExpTextConfig)
    assert config.model_type == "qwen4_exp_text"
    assert config.architectures == ["Qwen4ExpForCausalLM"]
    assert is_qwen4_exp(config)
