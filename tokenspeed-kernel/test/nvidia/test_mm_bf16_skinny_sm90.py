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

"""SM90 CuTe DSL skinny BF16 GEMM: selection by the measured table, values, capture."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().arch_version.major == 9),
    reason="the SM90 skinny BF16 GEMM is registered for Hopper only",
)

from tokenspeed_kernel.ops.gemm import cute_dsl, mm  # noqa: E402
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel.signature import (  # noqa: E402
    dense_tensor_format,
    format_signature,
)


def _traits(m, n, k):
    return {
        "m": m,
        "n": n,
        "k": k,
        "b_layout": "NK",
        "a_contiguous": True,
        "a_inner_stride_one": True,
        "a_ndim": 2,
        "is_cuda": True,
        "a_scales_inner_stride_one": True,
        "b_contiguous": True,
        "b_inner_stride_one": True,
        "b_scales_contiguous": True,
        "b_scales_inner_stride_one": True,
        "block_scale_layout": "canonical",
        "has_alpha": False,
        "out_contiguous": True,
        "out_dtype": torch.bfloat16,
        "out_inner_stride_one": True,
        "pdl_enabled": False,
        "operands_aligned_32": True,
        "out_aligned_32": True,
    }


def _selected(m, n, k):
    return select_kernel(
        "gemm",
        "mm",
        format_signature(
            a=dense_tensor_format(torch.bfloat16), b=dense_tensor_format(torch.bfloat16)
        ),
        traits=_traits(m, n, k),
    ).name


@pytest.mark.parametrize(
    "m,n,k,chosen",
    [
        (6, 1792, 5120, True),
        (8, 1792, 5120, False),  # measured slower than cuBLASLt
        (6, 1152, 5120, True),
        (8, 1152, 5120, False),  # measured slower than cuBLASLt
        (7, 32, 5120, False),  # not measured
        (8, 32, 5120, True),
        (6, 2048, 5120, False),  # shape outside the table
    ],
)
def test_selection_follows_the_measured_table(m, n, k, chosen):
    assert (_selected(m, n, k) == "cute_dsl_mm_bf16_skinny_sm90") is chosen


def _ulp(t):
    mag = t.float().abs().clamp_min(2.0**-14)
    return torch.exp2(torch.floor(torch.log2(mag)) - 7)


@pytest.mark.parametrize("m,n,k", sorted(cute_dsl._SM90_BF16_SKINNY_CONFIGS))
def test_values_match_fp32_within_one_bf16_rounding(m, n, k):
    gen = torch.Generator(device="cuda").manual_seed(m * 7 + n)
    a = torch.randn(m, k, generator=gen, device="cuda", dtype=torch.bfloat16)
    b = 0.02 * torch.randn(n, k, generator=gen, device="cuda", dtype=torch.bfloat16)
    cute_dsl.warm_sm90_bf16_skinny(a, b)
    got = mm(a, b)
    ref = a.float() @ b.float().T
    # One BF16 rounding of an FP32 accumulation, plus accumulation-order slack.
    assert ((got.float() - ref).abs() <= _ulp(ref) + 1e-3 * ref.abs().max()).all()


def test_graph_replay_reads_new_activations():
    m, n, k = 6, 1152, 5120
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = 0.02 * torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    cute_dsl.warm_sm90_bf16_skinny(a, b)
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    mm(a, b, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mm(a, b, out=out)
    a.copy_(torch.randn_like(a))
    graph.replay()
    assert torch.equal(
        out, cute_dsl.cute_dsl_mm_bf16_skinny_sm90(a, b, None, None, torch.bfloat16)
    )


def test_unwarmed_capture_fails_instead_of_compiling():
    m, n, k = 5, 32, 5120
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    cute_dsl._sm90_skinny_warmed.discard((a.device.index or 0, m, n, k))
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="not warmed"):
        with torch.cuda.graph(graph):
            cute_dsl.cute_dsl_mm_bf16_skinny_sm90(a, b, None, None, torch.bfloat16)
