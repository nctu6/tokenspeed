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

"""Dense BF16 GEMM for verify-sized row counts over wide weights.

A wide weight (MLP up projections, LM heads: ``N >= 32768``) at 97 to 192
rows: 64x128 tiles, the row tiles of one weight tile on consecutive programs
so they read it once from DRAM and again from L2.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

WIDE_BLOCK_M = 64
WIDE_BLOCK_N = 128
WIDE_BLOCK_K = 64
# Fewest weight rows the kernel serves, and the row range it measured best in.
WIDE_MIN_N = 32768
WIDE_MIN_M = 97
WIDE_MAX_M = 192


@triton.jit(do_not_specialize=["M"])
def _triton_mm_bf16_wide_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    out_ptr,
    M,
    stride_am,
    stride_bn,
    stride_om,
    N: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``out[:M] = a[:M] @ b.T (+ bias)``: one ``BLOCK_M x BLOCK_N`` tile.

    Programs walk the row tiles inside a weight tile, so a weight tile's
    row tiles run together and share it through L2. ``M`` is the only
    per-batch value and is not specialized; products accumulate in FP32 and
    round once to the output dtype.
    """
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    pid_n = pid // num_m
    pid_m = pid % num_m
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    tn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    # 64-bit tile bases (large weights, long outputs), 32-bit offsets inside.
    b_tile = b_ptr + (pid_n * BLOCK_N).to(tl.int64) * stride_bn
    row_mask = rm[:, None] < M
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for k in tl.range(0, K, BLOCK_K):
        a = tl.load(
            a_ptr + rm[:, None] * stride_am + (k + rk)[None, :],
            mask=row_mask,
            other=0.0,
        )
        # [BLOCK_K, BLOCK_N] view of the [N, K] weight: contiguous along K.
        b = tl.load(b_tile + tn[None, :] * stride_bn + (k + rk)[:, None])
        acc = tl.dot(a, b, acc)
    rn = pid_n * BLOCK_N + tn
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn).to(tl.float32)[None, :]
    out_tile = out_ptr + (pid_m * BLOCK_M).to(tl.int64) * stride_om
    tm = tl.arange(0, BLOCK_M)
    tl.store(
        out_tile + tm[:, None] * stride_om + rn[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=row_mask,
    )


def mm_bf16_wide(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """``A @ B.T (+ bias)`` for ``WIDE_MIN_M <= M <= WIDE_MAX_M`` BF16 rows.

    Args:
        A: ``[M, K]`` BF16 activations, unit inner stride.
        B: ``[N, K]`` BF16 weight with unit inner stride, ``N >= 32768``,
            ``N % 128 == 0``, ``K % 64 == 0``.
        bias: optional ``[N]`` bias added before the single rounding.
        out: optional ``[M, N]`` BF16 destination with unit inner stride.

    Returns:
        ``[M, N]`` BF16 output (``out`` when given).
    """
    m, k = A.shape
    n = B.shape[0]
    if not (
        WIDE_MIN_M <= m <= WIDE_MAX_M
        and n >= WIDE_MIN_N
        and A.stride(-1) == 1
        and B.stride(-1) == 1
        and B.shape[1] == k
        and n % WIDE_BLOCK_N == 0
        and k % WIDE_BLOCK_K == 0
    ):
        raise ValueError(
            f"mm_bf16_wide cannot run A {tuple(A.shape)} x B {tuple(B.shape)}"
        )
    if out is None:
        out = torch.empty((m, n), dtype=A.dtype, device=A.device)
    elif out.stride(-1) != 1:
        raise ValueError("mm_bf16_wide writes a unit-inner-stride output")
    # Measured on SM120: 3 stages up to two row tiles, 4 for three (Qwen2.5
    # 7B MLP up projection and LM heads, README).
    num_stages = 3 if m <= 2 * WIDE_BLOCK_M else 4
    grid = (triton.cdiv(m, WIDE_BLOCK_M) * (n // WIDE_BLOCK_N),)
    _triton_mm_bf16_wide_kernel[grid](
        A,
        B,
        bias if bias is not None else B,
        out,
        m,
        A.stride(0),
        B.stride(0),
        out.stride(0),
        N=n,
        K=k,
        HAS_BIAS=bias is not None,
        BLOCK_M=WIDE_BLOCK_M,
        BLOCK_N=WIDE_BLOCK_N,
        BLOCK_K=WIDE_BLOCK_K,
        num_warps=4,
        num_stages=num_stages,
    )
    return out
