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

"""MXFP4 MoE on Hopper through DeepGEMM's SM90 FP8 x FP4 grouped GEMM (``--moe-backend deep_gemm_fp4``).

Routed experts stay MXFP4 (E2M1 + 1x32 UE8M0 scales) in global memory. Both
expert GEMMs run FP8 WGMMA: the kernel widens the FP4 weights to E4M3 in
registers and applies each weight scale exactly per 32 K, while the
activations are quantized to E4M3 with one FP32 scale per row. The activation
rounding (a few percent relative error on the expert outputs, like the FlashInfer
W4A8 path) is the cost of running on the FP8 tensor cores instead of
dequantizing the weights to BF16 as Marlin does.

Per call: ``moe_align_block_size`` sorts the routes by expert and pads every
expert to ``block_m`` rows; one Triton kernel gathers and quantizes the rows,
GEMM1 (``[gate; up]``) runs, one kernel applies SwiGLU and quantizes again,
GEMM2 runs, and a last kernel sums the routes of each token with their weights
in FP32. Every buffer has the worst-case row count of the batch size, so the
call is CUDA-graph safe; the kernels skip the rows past the device-side total.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.moe._deep_gemm.fp4_w4a8 import (
    activate_quantize_routes_fp8,
    combine_routes,
    prepare_rows,
    scatter_quantize_fp8,
)
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty.cuda.marlin_moe import moe_align_block_size
from tokenspeed_kernel.thirdparty.cuda.moe import (
    ROUTE_PLAN_MAX_EXPERTS,
    moe_finalize_fuse_shared,
    moe_route_plan,
)

MXFP4_GROUP = 32
# GEMM1's N (2 * ispp) and GEMM2's K (ispp) set the intermediate alignment, GEMM1's K
# and GEMM2's N (hidden) the hidden one (``sm90_pack_fp4_weights``).
ISPP_ALIGNMENT = 64
HIDDEN_ALIGNMENT = 128
# Row blocks the GEMM is compiled for; one JIT kernel each, warmed at startup.
BLOCK_M_CHOICES = (16, 32, 64, 128)
# Most routes (tokens * top_k) the one-CTA route plan takes; a larger batch spreads the
# counting and the sort over CTAs. Measured by whole-graph replay of the TP4 decode
# graphs on H200 (384 experts, top-6): the plan saves 60-140 us per step up to 96
# tokens (576 routes) but costs 30-660 us at 144-288 tokens, although it is faster
# there when timed alone.
ROUTE_PLAN_MAX_ROUTES = 576
# Experts packed per step at load, bounding the temporary nibble expansion.
_PACK_CHUNK_EXPERTS = 8


# Hopper only: the kernel feeds FP8 WGMMA from registers (sm_90a).
CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"nvidia"}),
    min_arch_version=ArchVersion(9, 0),
    max_arch_version=ArchVersion(9, 9),
)


@dataclass(frozen=True)
class _DeepGemmFp4State:
    num_experts: int
    top_k: int
    hidden: int
    ispp: int


def block_m_for(num_tokens: int, top_k: int, num_experts: int) -> int:
    """GEMM row block for a batch: the smallest block that keeps the average expert busy.

    Measured on H200 with the V4.1 shapes (hidden 5120, 576 intermediate, top-6, 64
    experts): 16 rows win up to about 12 rows per expert, 32 up to 32, 64 up to 2048
    (DeepGEMM runs the 64-row tile two CTAs per SM, 12 % faster than one CTA, which
    puts it ahead of 128 rows until the average expert has about 2000 rows), 128
    beyond.

    Args:
        num_tokens: Tokens of the call (a graph bucket size under capture).
        top_k: Routes per token.
        num_experts: Local experts.

    Returns:
        One of ``BLOCK_M_CHOICES``.
    """
    average = num_tokens * top_k / num_experts
    if average <= 12:
        return 16
    if average <= 32:
        return 32
    if average <= 2048:
        return 64
    return 128


def _swiglu_limit(w: torch.nn.Module) -> float | None:
    """The checkpoint's SwiGLU clamp, or None for a plain ``silu(gate) * up``.

    A sigmoid multiplier (``alpha``) or an up-branch offset (``swiglu_beta``) has
    no epilogue here, so it is rejected instead of silently dropped.
    """
    swiglu_arg = w.swiglu_arg
    alpha = None if swiglu_arg is None else swiglu_arg.alpha
    if alpha not in (None, 1.0) or w.swiglu_beta not in (None, 0.0):
        raise ValueError(
            "DeepGEMM FP8 x FP4 MoE supports only standard SwiGLU with an optional "
            f"clamp limit; got alpha={alpha!r}, swiglu_beta={w.swiglu_beta!r}"
        )
    if swiglu_arg is None or swiglu_arg.limit is None:
        return None
    return float(swiglu_arg.limit)


def _deep_gemm():
    import deep_gemm

    if not hasattr(deep_gemm, "sm90_m_grouped_fp8_fp4_gemm_contiguous"):
        raise RuntimeError(
            "The installed deep_gemm has no SM90 FP8 x FP4 grouped GEMM; install "
            "the DeepGEMM branch that provides sm90_m_grouped_fp8_fp4_gemm_contiguous"
        )
    return deep_gemm


def deep_gemm_fp4_moe_weights(plan: dict, w: torch.nn.Module) -> _DeepGemmFp4State:
    """Rewrite the loader's MXFP4 experts into the SM90 kernel's tile layout, once.

    ``w13_weight`` / ``w2_weight`` (uint8 ``[E, N, K / 2]``) are rewritten in place
    (same bytes, no second copy); the E8M0 scales become the tiled
    ``[E, N / 128, ceil(K / 128), 128, 4]`` uint8 layout and replace their
    parameters.

    Args:
        plan: MoE plan (unused).
        w: Expert module holding the loader tensors.

    Returns:
        The state kept on ``w._moe_backend_state``.
    """
    del plan
    deep_gemm = _deep_gemm()
    if w.w13_input_layout != "concatenated":
        raise ValueError(
            "DeepGEMM FP8 x FP4 MoE needs the concatenated [w1 | w3] row layout"
        )
    w13, w2 = w.w13_weight.data, w.w2_weight.data
    w13_scale, w2_scale = w.w13_weight_scale.data, w.w2_weight_scale.data
    for name, tensor in (("w13_weight", w13), ("w2_weight", w2)):
        if tensor.dtype != torch.uint8 or tensor.ndim != 3:
            raise ValueError(f"{name} must be a rank-3 uint8 MXFP4 tensor")
    num_experts, two_ispp, packed_hidden = w13.shape
    hidden, ispp = packed_hidden * 2, w2.shape[2] * 2
    if two_ispp != 2 * ispp or w2.shape[:2] != (num_experts, hidden):
        raise ValueError(
            f"w13 {tuple(w13.shape)} and w2 {tuple(w2.shape)} disagree on experts, "
            "hidden or intermediate size"
        )
    if ispp % ISPP_ALIGNMENT or hidden % HIDDEN_ALIGNMENT:
        raise ValueError(
            f"DeepGEMM FP8 x FP4 MoE needs ispp % {ISPP_ALIGNMENT} == 0 and hidden % "
            f"{HIDDEN_ALIGNMENT} == 0, got ispp={ispp}, hidden={hidden}"
        )

    def _tile(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        scales = []
        for first in range(0, num_experts, _PACK_CHUNK_EXPERTS):
            chunk = slice(first, first + _PACK_CHUNK_EXPERTS)
            tiles, scale_tiles = deep_gemm.sm90_pack_fp4_weights(
                weight[chunk], scale[chunk]
            )
            weight[chunk] = tiles
            scales.append(scale_tiles)
        return torch.cat(scales)

    w13_scale_tiles = _tile(w13, w13_scale)
    w2_scale_tiles = _tile(w2, w2_scale)
    w.w13_weight_scale = torch.nn.Parameter(w13_scale_tiles, requires_grad=False)
    w.w2_weight_scale = torch.nn.Parameter(w2_scale_tiles, requires_grad=False)
    state = _DeepGemmFp4State(
        num_experts=num_experts, top_k=w.top_k, hidden=hidden, ispp=ispp
    )
    w._moe_backend_state = state
    return state


def plan_routes(
    topk_ids: torch.Tensor, block_m: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Sort the routes by expert and lay out the GEMM groups.

    A batch of up to ``ROUTE_PLAN_MAX_ROUTES`` routes does it in one CTA
    (``moe_route_plan``); a larger one uses ``moe_align_block_size`` (which
    spreads the counting and the sort over CTAs) and ``prepare_rows``. Both
    return the same things.

    Args:
        topk_ids: int32 ``[tokens, top_k]`` expert ids.
        block_m: GEMM row block.
        num_experts: Experts of the weights.

    Returns:
        ``(sorted_ids, total, layout, route_row, rows)`` as :func:`moe_route_plan`.
    """
    if (
        topk_ids.numel() <= ROUTE_PLAN_MAX_ROUTES
        and num_experts <= ROUTE_PLAN_MAX_EXPERTS
    ):
        return moe_route_plan(topk_ids, num_experts, block_m)
    sorted_ids, expert_ids, total = moe_align_block_size(topk_ids, block_m, num_experts)
    rows = -(-sorted_ids.numel() // block_m) * block_m
    layout, route_row = prepare_rows(
        sorted_ids, expert_ids, total, topk_ids.numel(), block_m, rows
    )
    return sorted_ids, total, layout, route_row, rows


def _moe(
    state: _DeepGemmFp4State,
    w: torch.nn.Module,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    block_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run both grouped GEMMs; returns ``(down, route_row)``, the unreduced routes.

    Only the GEMM operands of route rows are written; padding rows are left
    unwritten and nothing reads their outputs.
    """
    deep_gemm = _deep_gemm()
    num_tokens, top_k = topk_ids.shape
    num_routes = num_tokens * top_k
    sorted_ids, total, layout, route_row, rows = plan_routes(
        topk_ids.to(torch.int32), block_m, state.num_experts
    )
    a, sfa = scatter_quantize_fp8(x, route_row, top_k, rows)
    gate_up = torch.empty(rows, 2 * state.ispp, dtype=torch.bfloat16, device=x.device)
    deep_gemm.sm90_m_grouped_fp8_fp4_gemm_contiguous(
        a,
        sfa,
        w.w13_weight.data,
        w.w13_weight_scale.data,
        gate_up,
        layout,
        state.num_experts,
        2 * state.ispp,
        state.hidden,
        block_m,
    )
    a2, sfa2 = activate_quantize_routes_fp8(
        gate_up, sorted_ids, total, num_routes, _swiglu_limit(w)
    )
    down = torch.empty(rows, state.hidden, dtype=torch.bfloat16, device=x.device)
    deep_gemm.sm90_m_grouped_fp8_fp4_gemm_contiguous(
        a2,
        sfa2,
        w.w2_weight.data,
        w.w2_weight_scale.data,
        down,
        layout,
        state.num_experts,
        state.hidden,
        state.ispp,
        block_m,
    )
    return down, route_row


def deep_gemm_fp4_moe_warmup(plan: dict, w: torch.nn.Module) -> None:
    """Compile every GEMM block size and the glue kernels before the first request."""
    del plan
    state = w._moe_backend_state
    if not isinstance(state, _DeepGemmFp4State):
        raise TypeError("invalid DeepGEMM FP8 x FP4 MoE state")
    device = w.w13_weight.device
    x = torch.zeros(8, state.hidden, dtype=torch.bfloat16, device=device)
    # top_k is a compile-time constant of the combine kernel: warm the model's own
    ids = (torch.arange(state.top_k, device=device) % state.num_experts).to(torch.int32)
    ids = ids.expand(8, state.top_k).contiguous()
    weights = torch.ones(8, state.top_k, dtype=torch.float32, device=device)
    for block_m in BLOCK_M_CHOICES:
        down, route_row = _moe(state, w, x, ids, block_m)
        combine_routes(down, route_row, weights, x.shape[0])
        moe_finalize_fuse_shared(
            down,
            route_row[: ids.numel()],
            weights,
            x,
            top_k=state.top_k,
            hidden_dim=state.hidden,
        )
    torch.cuda.synchronize()


@register_kernel(
    "moe",
    "apply",
    name="deep_gemm_fp4_mxfp4_moe_apply",
    solution="deep_gemm_fp4",
    weight_preprocessor=deep_gemm_fp4_moe_weights,
    capability=CAPABILITY,
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={
        "weight_dtype": frozenset({"mxfp4"}),
        "activation": frozenset({"silu", "swiglu"}),
        "swiglu_form": frozenset({"standard"}),
        "expert_id_repeats": frozenset({False}),
        "routing_mode": frozenset({"precomputed_topk"}),
        "supports_deferred_finalize": frozenset({False, True}),
        "supports_ep": frozenset({False}),
        "supports_all_to_all_ep": frozenset({False}),
        "ispp_alignment": frozenset({ISPP_ALIGNMENT}),
        "hidden_alignment": frozenset({HIDDEN_ALIGNMENT}),
        "internal_activation_dtype": frozenset({"fp8"}),
        "supports_bias": frozenset({False}),
    },
    # Below the FlashInfer W4A8 leaf, which shares the "fp8" trait: this one runs
    # only when --moe-backend names it.
    priority=Priority.PORTABLE,
)
def deep_gemm_fp4_mxfp4_moe_apply(
    plan: dict,
    x: torch.Tensor,
    w: torch.nn.Module,
    router_logits: torch.Tensor,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    num_tokens_global: int | None = None,
    max_num_tokens_per_gpu: int | None = None,
    do_finalize: bool = True,
    enable_pdl: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply MXFP4 experts with FP8 activations through DeepGEMM's SM90 grouped GEMM.

    Args:
        plan: MoE plan (unused).
        x: bf16 hidden states ``[tokens, hidden]``.
        w: Module with the tiled weights and ``_moe_backend_state`` from
            :func:`deep_gemm_fp4_moe_weights`.
        router_logits: Unused; routing is precomputed.
        topk_weights: Route weights ``[tokens, top_k]``.
        topk_ids: Expert ids ``[tokens, top_k]``; one rank holds every expert.
        num_tokens_global: Unused.
        max_num_tokens_per_gpu: Unused.
        do_finalize: Must be true.
        enable_pdl: Unused.

    Returns:
        bf16 ``[tokens, hidden]``: the weighted sum of each token's expert outputs.
    """
    del plan, router_logits, num_tokens_global, max_num_tokens_per_gpu, enable_pdl
    if topk_weights is None or topk_ids is None:
        raise ValueError("DeepGEMM FP8 x FP4 MoE requires precomputed top-k")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"DeepGEMM FP8 x FP4 MoE needs bf16 input, got {x.dtype}")
    state = w._moe_backend_state
    if not isinstance(state, _DeepGemmFp4State):
        raise TypeError("invalid DeepGEMM FP8 x FP4 MoE state")
    num_tokens, top_k = topk_ids.shape
    weights = topk_weights.to(torch.float32)
    if num_tokens == 0:
        empty = x.new_empty(0, state.hidden)
        if do_finalize:
            return empty
        return empty, weights, topk_ids.new_empty(0, dtype=torch.int32)
    block_m = block_m_for(num_tokens, top_k, state.num_experts)
    down, route_row = _moe(state, w, x, topk_ids, block_m)
    if do_finalize:
        return combine_routes(down, route_row, weights, num_tokens)
    return down, weights, route_row[: num_tokens * top_k]


deep_gemm_fp4_mxfp4_moe_apply._tokenspeed_warmup = (  # type: ignore[attr-defined]
    deep_gemm_fp4_moe_warmup
)
