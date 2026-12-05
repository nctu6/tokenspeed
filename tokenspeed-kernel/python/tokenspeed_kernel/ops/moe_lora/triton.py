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

"""Per-expert LoRA deltas over the canonical routes of a routed MoE.

A route is ``token * top_k + k``. Each route with an adapter belongs to the
group ``slot * num_experts + expert``; the kernel adds
``B[group] @ (A[group] @ src[row])`` to ``out[route]``, with ``row`` the
route's token (gate/up, reading the hidden states) or the route itself
(down, reading the per-route intermediate). Groups are built on the device
with fixed-size sort and scatter, so a captured CUDA graph replays them for
any routing.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenspeed_kernel._triton import tl, triton


@dataclass(frozen=True)
class RoutedLora:
    """One MoE layer's adapter weights and this forward's per-row slots.

    ``G = num_slots * num_experts``; slot ``s`` expert ``e`` is group
    ``s * num_experts + e``. Scaling is folded into the B tensors; a slot
    holding a smaller rank is zero-padded.

    Attributes:
        row_slots: ``(>= tokens,)`` int32 adapter slot of each input row,
            ``-1`` for the base model.
        num_slots: Adapter slots.
        gate_up_a: ``(G, R, hidden)``.
        gate_up_b: ``(G, w13_rows, R)``, rows laid out like ``w13_weight``.
        down_a: ``(G, R, intermediate)``.
        down_b: ``(G, hidden, R)``.
    """

    row_slots: torch.Tensor
    num_slots: int
    gate_up_a: torch.Tensor
    gate_up_b: torch.Tensor
    down_a: torch.Tensor
    down_b: torch.Tensor


@triton.jit
def _routed_lora_kernel(
    src_ptr,
    out_ptr,
    sorted_routes_ptr,
    group_starts_ptr,
    a_ptr,
    b_ptr,
    num_groups,
    TOP_K: tl.constexpr,
    SRC_IS_TOKEN: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    problem_start = 0
    r_offs = tl.arange(0, R)
    k_offs = tl.arange(0, BLOCK_K)
    n_offs = tl.arange(0, BLOCK_N)
    for group in range(num_groups):
        start = tl.load(group_starts_ptr + group)
        count = tl.load(group_starts_ptr + group + 1) - start
        problem_tiles = tl.cdiv(count, BLOCK_M)
        while tile_idx >= problem_start and tile_idx < problem_start + problem_tiles:
            local = (tile_idx - problem_start) * BLOCK_M + tl.arange(0, BLOCK_M)
            row_mask = local < count
            routes = tl.load(sorted_routes_ptr + start + local, mask=row_mask, other=0)
            if SRC_IS_TOKEN:
                src_rows = routes // TOP_K
            else:
                src_rows = routes
            # Advance in int64: a group's weights and a route's row offset can
            # pass 2^31 elements.
            a_group = a_ptr + group.to(tl.int64) * (R * K)
            b_group = b_ptr + group.to(tl.int64) * (N * R)
            src_rows64 = src_rows.to(tl.int64)
            routes64 = routes.to(tl.int64)
            shrunk = tl.zeros((BLOCK_M, R), dtype=tl.float32)
            for k in range(0, K, BLOCK_K):
                k_mask = k + k_offs < K
                x = tl.load(
                    src_ptr + src_rows64[:, None] * K + k + k_offs[None, :],
                    mask=row_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                a = tl.load(
                    a_group + r_offs[:, None] * K + k + k_offs[None, :],
                    mask=k_mask[None, :],
                    other=0.0,
                )
                shrunk += tl.dot(x, a.T)
            # Round like a LoRA-A linear's output before the B projection.
            shrunk_in = shrunk.to(src_ptr.dtype.element_ty)
            for n in range(0, N, BLOCK_N):
                n_mask = n + n_offs < N
                b = tl.load(
                    b_group + (n + n_offs)[:, None] * R + r_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                )
                delta = tl.dot(shrunk_in, b.T)
                out_ptrs = out_ptr + routes64[:, None] * N + n + n_offs[None, :]
                out_mask = row_mask[:, None] & n_mask[None, :]
                current = tl.load(out_ptrs, mask=out_mask, other=0.0).to(tl.float32)
                tl.store(
                    out_ptrs,
                    (current + delta).to(out_ptr.dtype.element_ty),
                    mask=out_mask,
                )
            tile_idx += tl.num_programs(0)
        problem_start += problem_tiles


def routed_lora_groups(
    lora: RoutedLora, topk_ids: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort the routes by (slot, expert) group.

    Args:
        lora: The layer's adapters and per-row slots.
        topk_ids: ``(tokens, top_k)`` expert of each route.
        num_experts: Experts of the layer.

    Returns:
        ``(sorted_routes, group_starts)``: int32 route ids sorted by group
        (routes without an adapter last), and ``(G + 1,)`` int32 offsets of
        each group in them.
    """
    num_tokens, top_k = topk_ids.shape
    num_groups = lora.num_slots * num_experts
    slots = lora.row_slots[:num_tokens].to(torch.int64)[:, None]
    experts = topk_ids.to(torch.int64)
    valid = (slots >= 0) & (experts >= 0) & (experts < num_experts)
    keys = torch.where(
        valid, slots * num_experts + experts, torch.full_like(experts, num_groups)
    ).reshape(-1)
    sorted_routes = torch.argsort(keys, stable=True).to(torch.int32)
    counts = torch.zeros(num_groups + 1, dtype=torch.int32, device=keys.device)
    counts.scatter_add_(0, keys, torch.ones_like(keys, dtype=torch.int32))
    group_starts = torch.zeros(num_groups + 1, dtype=torch.int32, device=keys.device)
    torch.cumsum(counts[:num_groups], dim=0, out=group_starts[1:])
    return sorted_routes, group_starts


def routed_lora_add(
    src: torch.Tensor,
    out: torch.Tensor,
    sorted_routes: torch.Tensor,
    group_starts: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    top_k: int,
    src_is_token: bool,
) -> None:
    """``out[route] += B[g] @ (A[g] @ src[row])`` for every grouped route.

    Args:
        src: ``(rows, K)`` contiguous input: tokens or routes.
        out: ``(routes, N)`` contiguous output, updated in place.
        sorted_routes: From :func:`routed_lora_groups`.
        group_starts: From :func:`routed_lora_groups`.
        a: ``(G, R, K)`` contiguous; ``R`` a power of two >= 16.
        b: ``(G, N, R)`` contiguous.
        top_k: Routes per token.
        src_is_token: Whether ``src`` rows are tokens (route // top_k)
            rather than routes.
    """
    num_groups, rank, k = a.shape
    n = b.shape[1]
    assert src.is_contiguous() and out.is_contiguous()
    assert a.is_contiguous() and b.is_contiguous() and b.shape[2] == rank
    assert src.shape[1] == k and out.shape[1] == n
    assert rank >= 16 and rank & (rank - 1) == 0, rank
    if out.shape[0] == 0:
        return
    block_m = 16
    programs = torch.cuda.get_device_properties(src.device).multi_processor_count * 2
    _routed_lora_kernel[(programs,)](
        src,
        out,
        sorted_routes,
        group_starts,
        a,
        b,
        num_groups,
        TOP_K=top_k,
        SRC_IS_TOKEN=src_is_token,
        K=k,
        N=n,
        R=rank,
        BLOCK_M=block_m,
        BLOCK_N=64,
        BLOCK_K=64,
        num_warps=4,
    )


@dataclass(frozen=True)
class RoutedLoraGroups:
    """One forward's routes grouped by (slot, expert), from :func:`routed_lora_gate_up`."""

    sorted_routes: torch.Tensor
    group_starts: torch.Tensor
    top_k: int


def routed_lora_gate_up(
    lora: RoutedLora,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_rows: int,
    num_experts: int,
) -> tuple[torch.Tensor, RoutedLoraGroups]:
    """Group the routes and compute each route's gate/up delta.

    Args:
        lora: The layer's adapters and per-row slots.
        x: ``(tokens, hidden)`` contiguous input of the experts.
        topk_ids: ``(tokens, top_k)`` expert of each route.
        w13_rows: Output rows of the gate/up projection (``w13_weight.shape[1]``).
        num_experts: Experts of the layer.

    Returns:
        ``(delta, groups)``: ``(routes, w13_rows)`` delta in ``x.dtype`` (zero
        for routes without an adapter), laid out like ``w13_weight`` rows, for
        the experts' stage 1 to add before the activation; and the grouping
        :func:`routed_lora_down` reuses.
    """
    sorted_routes, group_starts = routed_lora_groups(lora, topk_ids, num_experts)
    top_k = topk_ids.shape[1]
    delta = torch.zeros((topk_ids.numel(), w13_rows), device=x.device, dtype=x.dtype)
    routed_lora_add(
        x,
        delta,
        sorted_routes,
        group_starts,
        lora.gate_up_a,
        lora.gate_up_b,
        top_k=top_k,
        src_is_token=True,
    )
    return delta, RoutedLoraGroups(sorted_routes, group_starts, top_k)


def routed_lora_down(
    lora: RoutedLora,
    groups: RoutedLoraGroups,
    intermediate: torch.Tensor,
    route_output: torch.Tensor,
) -> None:
    """Add each route's down delta to its output, before the weighted combine.

    Args:
        lora: The layer's adapters.
        groups: From :func:`routed_lora_gate_up` of the same forward.
        intermediate: ``(routes, intermediate)`` activated stage-1 output.
        route_output: ``(routes, hidden)`` stage-2 output, updated in place.
    """
    routed_lora_add(
        intermediate,
        route_output,
        groups.sorted_routes,
        groups.group_starts,
        lora.down_a,
        lora.down_b,
        top_k=groups.top_k,
        src_is_token=False,
    )
