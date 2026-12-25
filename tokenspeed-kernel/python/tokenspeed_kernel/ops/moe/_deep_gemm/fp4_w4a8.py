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

"""Row-routing and FP8 quantization kernels around DeepGEMM's SM90 FP8 x FP4 grouped GEMM.

The grouped GEMM reads expert-sorted rows, each expert padded to the GEMM's
``block_m``. ``moe_align_block_size`` produces that order (``sorted_ids``: route
ids ``token * top_k + k``, padded with ``num_routes``; ``expert_ids``: the expert
of each block). These kernels turn it into the GEMM operands and fold the result
back; every one of them skips the rows past the device-side padded total, so one
launch shape serves a CUDA graph bucket whatever the routing.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

FP8_MAX = 448.0
# Floor of the per-row amax: an all-zero row quantizes to zeros with a finite scale.
_AMAX_FLOOR = 1e-4
_ROWS_PER_PROGRAM = 1024
_COMBINE_BLOCK = 1024


# Row and route counts change with every batch: never specialize on their value
@triton.jit(do_not_specialize=["num_routes", "num_rows"])
def _prepare_rows_kernel(
    sorted_ids_ptr,
    expert_ids_ptr,
    total_ptr,
    layout_ptr,
    route_row_ptr,
    num_routes,
    num_rows,
    block_m: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # ``layout[r]`` is read by the GEMM only at block starts (the expert of the
    # block, -1 past the padded total); ``route_row[route]`` is the GEMM row
    # holding that route, which the combine reads back.
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    total = tl.load(total_ptr)
    live = rows < total
    route = tl.load(sorted_ids_ptr + rows, mask=live, other=num_routes)
    tl.store(route_row_ptr + route, rows.to(tl.int32), mask=live & (route < num_routes))
    is_start = (rows % block_m) == 0
    expert = tl.load(expert_ids_ptr + rows // block_m, mask=live & is_start, other=-1)
    tl.store(layout_ptr + rows, expert, mask=is_start & (rows < num_rows))


@triton.jit(do_not_specialize=["num_routes", "top_k"])
def _gather_quantize_kernel(
    x_ptr,
    sorted_ids_ptr,
    total_ptr,
    a_ptr,
    sfa_ptr,
    num_routes,
    top_k,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= tl.load(total_ptr):
        return
    route = tl.load(sorted_ids_ptr + row)
    cols = tl.arange(0, BLOCK_K)
    mask = (cols < K) & (route < num_routes)
    token = (route // top_k).to(tl.int64)
    x = tl.load(x_ptr + token * K + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4) / 448.0
    tl.store(a_ptr + row * K + cols, (x / scale).to(tl.float8e4nv), mask=cols < K)
    tl.store(sfa_ptr + row, scale)


@triton.jit
def _activate_quantize_kernel(
    gate_up_ptr,
    total_ptr,
    a_ptr,
    sfa_ptr,
    limit,
    HAS_LIMIT: tl.constexpr,
    I: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= tl.load(total_ptr):
        return
    cols = tl.arange(0, BLOCK_I)
    mask = cols < I
    gate = tl.load(gate_up_ptr + row * (2 * I) + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    up = tl.load(gate_up_ptr + row * (2 * I) + I + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_LIMIT:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    act = gate * tl.sigmoid(gate) * up
    scale = tl.maximum(tl.max(tl.abs(act), axis=0), 1e-4) / 448.0
    tl.store(a_ptr + row * I + cols, (act / scale).to(tl.float8e4nv), mask=mask)
    tl.store(sfa_ptr + row, scale)


@triton.jit
def _combine_kernel(
    down_ptr,
    route_row_ptr,
    weights_ptr,
    out_ptr,
    top_k: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < H
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(top_k):
        route = token * top_k + k
        row = tl.load(route_row_ptr + route).to(tl.int64)
        weight = tl.load(weights_ptr + route)
        value = tl.load(down_ptr + row * H + cols, mask=mask, other=0.0)
        acc += value.to(tl.float32) * weight
    tl.store(out_ptr + token * H + cols, acc.to(tl.bfloat16), mask=mask)


def prepare_rows(
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    total: torch.Tensor,
    num_routes: int,
    block_m: int,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the GEMM's group layout and the route -> row map.

    Args:
        sorted_ids: int32 ``[>= rows]`` padded route ids from ``moe_align_block_size``.
        expert_ids: int32 expert of each ``block_m`` block.
        total: int32 device scalar, padded row count.
        num_routes: ``tokens * top_k`` (the padding id).
        block_m: GEMM row block.
        rows: Static row capacity of the GEMM operands (multiple of ``block_m``).

    Returns:
        ``(layout, route_row)``: int32 ``[rows]`` group of each block start (-1 past
        ``total``; other entries are unspecified) and int32 ``[num_routes + 1]`` row of
        each route (the last entry is unspecified). ``moe_align_block_size`` gives
        every route a row, so no entry of the first ``num_routes`` is left unset.
    """
    layout = torch.empty(rows, dtype=torch.int32, device=sorted_ids.device)
    # Every route of ``topk_ids`` owns a slot in ``sorted_ids``, so the kernel
    # writes every entry that is read; no fill is needed.
    route_row = torch.empty(num_routes + 1, dtype=torch.int32, device=sorted_ids.device)
    grid = (triton.cdiv(rows, _ROWS_PER_PROGRAM),)
    _prepare_rows_kernel[grid](
        sorted_ids,
        expert_ids,
        total,
        layout,
        route_row,
        num_routes,
        rows,
        block_m=block_m,
        BLOCK=_ROWS_PER_PROGRAM,
    )
    return layout, route_row


def gather_quantize_fp8(
    x: torch.Tensor,
    sorted_ids: torch.Tensor,
    total: torch.Tensor,
    top_k: int,
    num_routes: int,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather ``x`` rows in GEMM order and quantize each to E4M3 with its own fp32 scale.

    Args:
        x: bf16 ``[tokens, K]``.
        sorted_ids: int32 padded route ids; ``route // top_k`` is the token row.
        total: int32 device scalar, padded row count.
        top_k: Routes per token.
        num_routes: The padding id (``tokens * top_k``).
        rows: Static row capacity of the result.

    Returns:
        ``(a, scale)``: float8_e4m3fn ``[rows, K]`` (padding rows zero) and fp32 ``[rows]``;
        rows past ``total`` are unspecified.
    """
    k = x.shape[1]
    a = torch.empty(rows, k, dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty(rows, dtype=torch.float32, device=x.device)
    _gather_quantize_kernel[(rows,)](
        x,
        sorted_ids,
        total,
        a,
        scale,
        num_routes,
        top_k,
        K=k,
        BLOCK_K=triton.next_power_of_2(k),
    )
    return a, scale


def activate_quantize_fp8(
    gate_up: torch.Tensor, total: torch.Tensor, limit: float | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``silu(gate) * up`` of ``[rows, 2 * I]`` (gate columns first), quantized per row to E4M3.

    Args:
        gate_up: bf16 GEMM1 output.
        total: int32 device scalar; rows past it are skipped.
        limit: SwiGLU clamp (gate from above, up on both sides) or None.

    Returns:
        ``(a, scale)``: float8_e4m3fn ``[rows, I]`` and fp32 ``[rows]``.
    """
    rows, two_i = gate_up.shape
    inter = two_i // 2
    a = torch.empty(rows, inter, dtype=torch.float8_e4m3fn, device=gate_up.device)
    scale = torch.empty(rows, dtype=torch.float32, device=gate_up.device)
    _activate_quantize_kernel[(rows,)](
        gate_up,
        total,
        a,
        scale,
        0.0 if limit is None else limit,
        HAS_LIMIT=limit is not None,
        I=inter,
        BLOCK_I=triton.next_power_of_2(inter),
    )
    return a, scale


def combine_routes(
    down: torch.Tensor,
    route_row: torch.Tensor,
    topk_weights: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """``out[t] = sum_k topk_weights[t, k] * down[route_row[t * top_k + k]]``, accumulated in fp32.

    Args:
        down: bf16 ``[rows, H]`` GEMM2 output.
        route_row: int32 row of each route.
        topk_weights: fp32 ``[tokens, top_k]``.
        num_tokens: ``tokens``.

    Returns:
        bf16 ``[tokens, H]``.
    """
    hidden = down.shape[1]
    top_k = topk_weights.shape[1]
    out = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device=down.device)
    if num_tokens == 0:
        return out
    _combine_kernel[(num_tokens, triton.cdiv(hidden, _COMBINE_BLOCK))](
        down,
        route_row,
        topk_weights,
        out,
        top_k=top_k,
        H=hidden,
        BLOCK=_COMBINE_BLOCK,
    )
    return out
