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

"""MoE kernels: fused finalize + shared-output residual, one-CTA route plan."""

import functools
from pathlib import Path
from typing import Optional

import torch
from tokenspeed_kernel.platform import pdl_enabled


@functools.cache
def _load_moe_finalize_fuse_shared_module():
    import tvm_ffi

    objs_dir = Path(__file__).parent / "objs" / "moe_finalize_fuse_shared"
    so_path = objs_dir / "moe_finalize_fuse_shared.so"
    if not so_path.exists():
        raise RuntimeError(
            f"tokenspeed_kernel moe_finalize_fuse_shared library not found at {so_path}. "
            "Run: pip install -e tokenspeed_kernel/python/"
        )
    return tvm_ffi.load_module(str(so_path))


def moe_finalize_fuse_shared(
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: Optional[torch.Tensor],
    top_k: int,
    enable_pdl: bool | None = None,
    *,
    hidden_dim: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused MoE finalize + optional shared-output residual (bf16, SM>=90).

    Computes, per token ``t``::

        out[t] = Σ_k expert_weights[t, k] * gemm2_out[permuted_idx(t, k)]
               + shared_output[t]                      # if non-null

    Shared-expert-sink form: when ``expert_weights`` has ``top_k + S``
    columns (S > 0), ``shared_output`` must be the un-weighted per-expert
    outputs ``[S, num_tokens, hidden_dim]`` and the tail columns are
    applied here instead::

        out[t] = Σ_k w[t, k] * gemm2_out[permuted_idx(t, k)]
               + Σ_s w[t, top_k + s] * shared_output[s, t]

    Replaces the flashinfer built-in finalize kernel + the native
    ``routed + shared`` tensor add. The caller is responsible for ensuring
    ``shared_output`` is ready on the current stream (e.g. via
    ``current_stream.wait_stream(alt_stream)``).

    Expert-weight scale convention: ``expert_weights`` are read verbatim.
    In the DSv3/K2.5 path they already carry ``routed_scaling_factor``
    because TopK folds it in, so this kernel does not apply any additional
    scale.

    Args:
        gemm2_out: ``[total_num_padded_tokens, hidden_dim_padded]`` bf16 —
            raw permuted MoE output when the flashinfer runner was called
            with ``do_finalize=False``.
        expanded_idx_to_permuted_idx: ``[num_tokens * top_k]`` int32 —
            permute map (``-1`` means "drop this slot").
        expert_weights: ``[num_tokens, top_k]`` or ``[num_tokens, top_k + S]``
            float32 or bfloat16 — per-token weights, already scaled. Columns
            beyond ``top_k`` are shared-expert-sink weights (``S <= 8``).
            DSv3/K2.5 trtllm backends use float32
            (``_routing_logits_dtype = torch.float32``); other backends use
            bf16. The kernel is templated on this dtype.
        shared_output: ``[num_tokens, hidden_dim]`` bf16 residual (added
            verbatim; only valid with ``top_k``-column weights),
            ``[S, num_tokens, hidden_dim]`` bf16 un-weighted shared-expert
            outputs (weighted by the tail columns), or ``None``.
        top_k: top-k count (must be ``<= 64``).
        enable_pdl: honor upstream/downstream PDL. Uses the platform default
            when omitted.
        hidden_dim: Original output width before padding. Must match the
            shared-output width when shared_output is provided.
        out: Optional caller-owned ``[num_tokens, hidden_dim]`` contiguous bf16
            destination (for example the buffer the next all-reduce reads in
            place); a new tensor is allocated when omitted.

    Returns:
        ``[num_tokens, hidden_dim]`` bf16.
    """
    assert gemm2_out.dtype == torch.bfloat16
    assert expert_weights.dtype in (torch.float32, torch.bfloat16)
    assert expanded_idx_to_permuted_idx.dtype == torch.int32
    assert gemm2_out.dim() == 2
    assert expert_weights.dim() == 2
    num_tokens, num_weight_cols = expert_weights.shape
    num_shared = num_weight_cols - top_k
    assert num_shared >= 0
    assert 0 < hidden_dim <= gemm2_out.shape[1]
    if shared_output is not None:
        assert shared_output.dtype == torch.bfloat16
        if num_shared == 0:
            assert shared_output.dim() == 2
            assert shared_output.shape[0] == num_tokens
        else:
            assert shared_output.dim() == 3
            assert shared_output.shape[:2] == (num_shared, num_tokens)
        assert shared_output.shape[-1] == hidden_dim
    else:
        assert num_shared == 0, "shared weight columns require shared_output"

    if out is None:
        out = torch.empty(
            num_tokens, hidden_dim, dtype=torch.bfloat16, device=gemm2_out.device
        )
    elif (
        out.shape != (num_tokens, hidden_dim)
        or out.dtype != torch.bfloat16
        or out.device != gemm2_out.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must be a contiguous bf16 [num_tokens, hidden_dim] tensor on the "
            f"device of gemm2_out, got {tuple(out.shape)} {out.dtype} {out.device}"
        )
    # Idle DP ranks may finalize 0 tokens; the kernel launch cannot take
    # an empty grid, so return the empty output directly.
    if num_tokens == 0:
        return out
    # The C++ side uses numel()==0 to mean "no shared bias"; pass an empty
    # placeholder when the caller didn't provide one. Avoids optional-tensor
    # plumbing through tvm_ffi.
    if shared_output is None:
        shared_output = gemm2_out.new_empty((0, 0), dtype=torch.bfloat16)

    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    mod = _load_moe_finalize_fuse_shared_module()
    mod.moe_finalize_fuse_shared(
        out,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        int(top_k),
        bool(enable_pdl),
    )
    return out


@functools.cache
def _load_moe_route_plan_module():
    import tvm_ffi

    objs_dir = Path(__file__).parent / "objs" / "moe_route_plan"
    so_path = objs_dir / "moe_route_plan.so"
    if not so_path.exists():
        raise RuntimeError(
            f"tokenspeed_kernel moe_route_plan library not found at {so_path}. "
            "Run: pip install -e tokenspeed_kernel/python/"
        )
    return tvm_ffi.load_module(str(so_path))


# Experts the route plan holds one per thread (1024 threads, one lane for masked ids).
ROUTE_PLAN_MAX_EXPERTS = 1023


def moe_route_plan(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_m: int,
    enable_pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Sort a small batch's routes by expert in one CTA (SM>=90).

    Replaces ``moe_align_block_size``, the route sort and the row-layout
    kernel of the DeepGEMM FP8 x FP4 MoE: every expert's routes get
    consecutive rows, padded to ``block_m``.

    Args:
        topk_ids: int32 ``[tokens, top_k]`` expert ids in ``[-1, num_experts)``
            (-1 is a masked route that still takes a row); contiguous.
        num_experts: Experts of the weights, at most ``ROUTE_PLAN_MAX_EXPERTS``.
        block_m: GEMM row block.
        enable_pdl: Programmatic dependent launch; None follows the platform.

    Returns:
        ``(sorted_ids, total, layout, route_row, rows)``: int32 route id
        (``token * top_k + k``) of each padded row, ``num_routes`` for a padding
        row (valid below ``total``); the int32 device scalar padded row count;
        int32 ``[rows]`` GEMM group of each block start (-1 past ``total``, other
        entries unspecified); int32 ``[num_routes + 1]`` row of each route (the
        last entry unspecified); and the static row capacity ``rows`` (a
        multiple of ``block_m``) of the GEMM operands.
    """
    num_routes = topk_ids.numel()
    lanes = num_experts + 1
    if num_routes < lanes:
        max_padded = num_routes * block_m
    else:
        max_padded = num_routes + lanes * (block_m - 1)
    rows = -(-max_padded // block_m) * block_m
    device = topk_ids.device
    sorted_ids = torch.empty(max_padded, dtype=torch.int32, device=device)
    total = torch.empty(1, dtype=torch.int32, device=device)
    layout = torch.empty(rows, dtype=torch.int32, device=device)
    route_row = torch.empty(num_routes + 1, dtype=torch.int32, device=device)
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    _load_moe_route_plan_module().moe_route_plan(
        topk_ids,
        sorted_ids,
        total,
        layout,
        route_row,
        int(num_experts),
        int(block_m),
        bool(enable_pdl),
    )
    return sorted_ids, total, layout, route_row, rows
