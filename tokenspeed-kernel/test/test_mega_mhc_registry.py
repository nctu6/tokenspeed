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
"""Arch gates of the shifted MegaMHC leaves (registry only, no GPU needed)."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.residual import (  # noqa: F401
    deep_gemm as _residual_deep_gemm,
)
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_BF16 = format_signature(residual=dense_tensor_format(torch.bfloat16))
_BF16_LEAF = "deep_gemm_mhc_shifted_post_pre_norm"
_FP8_LEAF = "deep_gemm_mhc_shifted_post_pre_norm_quantize_fp8"


def _select(mode, platform):
    return select_kernel("residual", mode, _BF16, platform=platform).name


@pytest.mark.parametrize("fixture", ["h100_platform", "b200_platform", "b300_platform"])
def test_bf16_variant_selected_on_hopper_and_sm100_family(fixture, request):
    platform = request.getfixturevalue(fixture)
    assert _select("mhc_shifted_post_pre_norm", platform) == _BF16_LEAF


@pytest.mark.parametrize("fixture", ["b200_platform", "b300_platform"])
def test_fp8_variant_selected_on_sm100_family(fixture, request):
    platform = request.getfixturevalue(fixture)
    assert _select("mhc_shifted_post_pre_norm_quantize_fp8", platform) == _FP8_LEAF


@pytest.mark.parametrize(
    "mode", ["mhc_shifted_post_pre_norm", "mhc_shifted_post_pre_norm_quantize_fp8"]
)
@pytest.mark.parametrize(
    "fixture", ["a100_platform", "mi350_platform", "mi450_platform", "sm120_platform"]
)
def test_rejected_on_other_platforms(fixture, mode, request):
    platform = request.getfixturevalue(fixture)
    with pytest.raises(NoKernelFoundError):
        _select(mode, platform)


def test_fp8_variant_rejected_on_hopper(h100_platform):
    with pytest.raises(NoKernelFoundError):
        _select("mhc_shifted_post_pre_norm_quantize_fp8", h100_platform)
