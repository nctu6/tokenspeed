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
"""``--deepseek-v41-decode-attention-kernel``: server args, spec and model gating."""

import sys
from pathlib import Path

import pytest

from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import DeepseekV41Config
from tokenspeed.runtime.utils.server_args import ServerArgs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")


def _args(**kwargs):
    return ServerArgs(model="x", device="cuda", attn_tp_size=4, ep_size=4, **kwargs)


def test_default_is_flashmla():
    assert _args().deepseek_v41_decode_attention_kernel == "flashmla"


def test_h16_is_accepted_on_its_own():
    assert _args(deepseek_v41_decode_attention_kernel="h16")


def test_unknown_kernel_is_rejected():
    with pytest.raises(ValueError, match="must be flashmla or h16"):
        _args(deepseek_v41_decode_attention_kernel="triton")


def test_h16_excludes_the_head_exchange():
    with pytest.raises(ValueError, match="excludes"):
        _args(
            deepseek_v41_decode_attention_kernel="h16",
            deepseek_v41_decode_attention_exchange_min_tokens=512,
        )


def test_cli_flag_round_trips():
    import argparse

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = parser.parse_args(
        ["--model", "x", "--deepseek-v41-decode-attention-kernel", "h16"]
    )
    assert parsed.deepseek_v41_decode_attention_kernel == "h16"
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--model", "x", "--deepseek-v41-decode-attention-kernel", "nope"]
        )


def test_spec_field_defaults_to_flashmla():
    assert (
        DeepseekV41Config.__dataclass_fields__["decode_attention_kernel"].default
        == "flashmla"
    )
