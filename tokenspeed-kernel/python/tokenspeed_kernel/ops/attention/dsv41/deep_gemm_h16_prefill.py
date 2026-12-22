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
"""Sparse MLA prefill for exactly 16 query heads over a BF16 KV workspace (SM90).
FlashMLA's sparse prefill computes 64 heads per WGMMA, so a 16-head
attention-TP rank pads its queries to 64 and spends three quarters of every
MMA on zeros. This leaf is DeepGEMM's ``sm90_sparse_mla_prefill_h16``: the 64
rows of one WGMMA are four consecutive query tokens times their 16 heads. A
prepass builds the union of the four tokens' index lists with a per-row token
mask, so a KV row that several neighbouring tokens select (their sliding
windows and, at short and medium contexts, most selected compressed rows) is
gathered once and serves all of them. It serves ``dsv41_selected_prefill_h16``
only; callers select it explicitly and a missing build raises instead of
falling back to FlashMLA.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    prepare_cuda_toolkit_env,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

H16_PREFILL_HEADS = 16
H16_PREFILL_DIM = 512
# The union prepass keeps four index lists in one shared-memory hash table.
H16_PREFILL_MAX_CAPACITY = 1024
_DEEP_GEMM = None
if current_platform().is_hopper and has_optional_package("deep_gemm"):
    prepare_cuda_toolkit_env()
    import deep_gemm as _deep_gemm

    if hasattr(_deep_gemm, "sm90_sparse_mla_prefill_h16"):
        _DEEP_GEMM = _deep_gemm


def is_h16_prefill_available() -> bool:
    """Whether the DeepGEMM build here carries the 16-head sparse prefill kernel."""
    return _DEEP_GEMM is not None


@register_kernel(
    "attention",
    "dsv41_selected_prefill_h16",
    name="deep_gemm_dsv41_selected_prefill_h16",
    solution="deep_gemm",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 9),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
    priority=Priority.SPECIALIZED,
)
def deep_gemm_selected_prefill_h16(
    q: torch.Tensor,
    prefill_kv: torch.Tensor,
    prefill_indices: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor | None,
    *,
    lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Joint softmax over each query's selected workspace rows with one sink, BF16.
    ``q`` is BF16 ``[T, 16, 512]`` (rows may be strided). ``prefill_kv`` is the
    BF16 workspace ``[rows, 1, 512]`` (or ``[rows, 512]``) and
    ``prefill_indices`` the integer ``[T, capacity]`` workspace rows of every
    query, -1 for unused slots, in any order; ``capacity`` is at most
    ``H16_PREFILL_MAX_CAPACITY`` and the valid entries of one query must be
    distinct (a repeated row counts once). ``attn_sink`` is FP32 ``[16]`` (a
    longer padded vector is read for its first 16 heads) or None. A query with
    no valid index returns zero; an index at or past the workspace's row count
    makes the kernel print it and trap (the CUDA context is lost; there is no
    clamping). LSE output is not provided.
    """
    if _DEEP_GEMM is None:
        raise ImportError(
            "16-head sparse prefill requires a DeepGEMM build with sm90_sparse_mla_prefill_h16"
        )
    if lse is not None:
        raise ValueError("16-head prefill does not return LSE")
    if (
        q.ndim != 3
        or q.shape[1:] != (H16_PREFILL_HEADS, H16_PREFILL_DIM)
        or q.dtype != torch.bfloat16
    ):
        raise ValueError("16-head prefill query must be BF16 [tokens, 16, 512]")
    tokens = q.shape[0]
    if out is None:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    elif out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous():
        raise ValueError("out must be a contiguous BF16 tensor shaped like the query")
    if tokens == 0:
        return out
    if (
        prefill_kv.dtype != torch.bfloat16
        or prefill_kv.shape[-1] != H16_PREFILL_DIM
        or prefill_kv.ndim not in (2, 3)
        or (prefill_kv.ndim == 3 and prefill_kv.shape[1] != 1)
    ):
        raise ValueError("prefill_kv must be BF16 [rows, 1, 512] or [rows, 512]")
    if (
        prefill_indices.ndim != 2
        or prefill_indices.shape[0] != tokens
        or prefill_indices.dtype not in (torch.int32, torch.int64)
        or not 1 <= prefill_indices.shape[1] <= H16_PREFILL_MAX_CAPACITY
    ):
        raise ValueError(
            "prefill_indices must be integer [tokens, capacity] with "
            f"1 <= capacity <= {H16_PREFILL_MAX_CAPACITY}"
        )
    if any(
        t is not None and t.device != q.device
        for t in (prefill_kv, prefill_indices, attn_sink, out)
    ):
        raise ValueError("all selected-prefill tensors must share the query device")
    indices = prefill_indices.to(torch.int32)
    if indices.stride(1) != 1:
        indices = indices.contiguous()
    sink = None
    if attn_sink is not None:
        if attn_sink.dtype != torch.float32 or attn_sink.numel() < H16_PREFILL_HEADS:
            raise ValueError("attention sink must be FP32 with at least 16 heads")
        sink = attn_sink.reshape(-1)[:H16_PREFILL_HEADS].contiguous()
    # The row count is a runtime argument (not part of the JIT key). The kernel traps with a
    # message on any index at or past it instead of reading outside the workspace.
    _DEEP_GEMM.sm90_sparse_mla_prefill_h16(
        q,
        prefill_kv,
        prefill_kv.shape[0],
        indices,
        out,
        sink,
        float(softmax_scale),
    )
    return out
