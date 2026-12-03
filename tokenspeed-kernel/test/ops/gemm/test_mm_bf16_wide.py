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

"""Wide-weight dense BF16 GEMM (97 to 192 rows): values, selection and
compile stability."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.gemm._triton import wide
from tokenspeed_kernel.ops.gemm.triton import triton_mm_bf16_wide
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_triton_compile

platform = current_platform()
pytestmark = pytest.mark.skipif(
    not platform.is_nvidia, reason="tl.dot BF16 wide GEMM test runs on NVIDIA"
)

# A wide MLP up projection and a short-K LM head-like weight.
SHAPES = [(32768, 1024), (33024, 512)]


def _operands(m, n, k, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    a = torch.randn(m, k, generator=gen, device=device, dtype=torch.bfloat16)
    b = 0.05 * torch.randn(n, k, generator=gen, device=device, dtype=torch.bfloat16)
    bias = torch.randn(n, generator=gen, device=device, dtype=torch.bfloat16)
    return a, b, bias


def _ulp(t: torch.Tensor) -> torch.Tensor:
    mag = t.float().abs().clamp_min(2.0**-14)
    return torch.exp2(torch.floor(torch.log2(mag)) - 7)


def _close(out, ref) -> bool:
    # FP32 accumulation, one rounding: within one BF16 ulp of the FP32 value
    # plus FP32 summation-order noise.
    return bool(((out.float() - ref).abs() <= _ulp(ref) + 1e-3 * ref.abs().max()).all())


# Both ends of the range, a partial and a full last row tile, both stage counts.
@pytest.mark.parametrize("m", [97, 128, 129, 150, 192])
@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("with_bias", [True, False])
def test_wide_matches_fp32_reference(m, n, k, with_bias, device):
    a, b, bias = _operands(m, n, k, m * 7 + n, device)
    bias = bias if with_bias else None
    out = triton_mm_bf16_wide(a, b, None, None, torch.bfloat16, bias=bias)
    ref = a.float() @ b.float().T
    if bias is not None:
        ref = ref + bias.float()
    assert _close(out, ref)


def test_wide_writes_out_and_reads_strided_rows(device):
    a_wide, b, bias = _operands(100, 32768, 2 * 512, 3, device)
    a = a_wide[:, 512:]
    b = b[:, :512].contiguous()
    out_wide = torch.full((100, 32768 + 128), 7.0, device=device, dtype=torch.bfloat16)
    out = out_wide[:, :32768]
    got = triton_mm_bf16_wide(a, b, None, None, torch.bfloat16, bias=bias, out=out)
    assert got.data_ptr() == out.data_ptr()
    assert _close(out, a.float() @ b.float().T + bias.float())
    # Columns outside the view are untouched.
    assert (out_wide[:, 32768:] == 7.0).all()


@pytest.mark.parametrize(
    "m,n,k",
    [(96, 32768, 512), (193, 32768, 512), (128, 16384, 512), (128, 32768 + 64, 512)],
)
def test_wide_rejects_unsupported_shapes(m, n, k, device):
    a, b, _ = _operands(m, n, k, 0, device)
    with pytest.raises(ValueError):
        triton_mm_bf16_wide(a, b, None, None, torch.bfloat16)


@pytest.mark.skipif(
    not (
        platform.is_nvidia
        and platform.arch_version.major == 12
        and platform.arch_version.minor == 0
    ),
    reason="registered for NVIDIA SM120 only",
)
@pytest.mark.parametrize(
    "m,n,expected",
    [
        (97, 32768, "triton_mm_bf16_wide"),
        (192, 33024, "triton_mm_bf16_wide"),
        (96, 32768, None),
        (193, 32768, None),
        (128, 16384, None),
    ],
)
def test_mm_selects_wide_for_verify_rows_on_sm120(m, n, expected, device):
    k = 512
    a, b, _ = _operands(m, n, k, 1, device)
    traits = {
        "m": m,
        "n": n,
        "k": k,
        "b_layout": "NK",
        "a_inner_stride_one": True,
        "a_ndim": 2,
        "is_cuda": True,
        "a_scales_inner_stride_one": True,
        "b_inner_stride_one": True,
        "b_scales_inner_stride_one": True,
        "block_scale_layout": "canonical_blackwell",
        "out_dtype": torch.bfloat16,
        "out_inner_stride_one": True,
        "pdl_enabled": False,
    }
    kernel = select_kernel(
        "gemm",
        "mm",
        format_signature(
            a=dense_tensor_format(torch.bfloat16), b=dense_tensor_format(torch.bfloat16)
        ),
        traits=traits,
    )
    if expected is None:
        assert kernel.name != "triton_mm_bf16_wide"
        return
    assert kernel.name == expected
    # The public mm runs the selected kernel.
    assert _close(mm(a, b), a.float() @ b.float().T)


def test_wide_compiles_nothing_new_across_verify_rows(device):
    operands = {shape: _operands(192, *shape, sum(shape), device) for shape in SHAPES}
    # One warm-up per stage count.
    for a, b, bias in operands.values():
        for m in (100, 150):
            triton_mm_bf16_wide(a[:m], b, None, None, torch.bfloat16, bias=bias)
    with assert_no_triton_compile(wide._triton_mm_bf16_wide_kernel):
        for m in range(97, 193):
            for a, b, bias in operands.values():
                triton_mm_bf16_wide(a[:m], b, None, None, torch.bfloat16, bias=bias)
        torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_wide_output_past_two_billion_elements(device):
    # 192 rows of a 2**24-row weight: the last output tiles start past element
    # 2**31; only the far end is checked.
    n, k = 1 << 24, 64
    free, _ = torch.cuda.mem_get_info()
    if free < (n * k + 192 * n) * 2 + (1 << 30):
        pytest.skip("needs 9 GiB of free device memory")
    gen = torch.Generator(device=device).manual_seed(5)
    a = torch.randn(192, k, generator=gen, device=device, dtype=torch.bfloat16)
    b = torch.zeros(n, k, device=device, dtype=torch.bfloat16)
    b[-128:] = 0.05 * torch.randn(
        128, k, generator=gen, device=device, dtype=torch.bfloat16
    )
    out = triton_mm_bf16_wide(a, b, None, None, torch.bfloat16)
    ref = a.float() @ b[-128:].float().T
    assert _close(out[:, -128:], ref)
