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

"""Sparse MLA decode for exactly 16 query heads over V4 cache rows (SM90).

FlashMLA's sparse decode computes 64 heads per tile, so a 16-head attention-TP
rank pads its queries to 64 and spends four times the MMA work. This leaf is
DeepGEMM's ``sm90_sparse_mla_decode_h16``: the 16 heads are the M dimension of
``mma.sync.m16n8k16`` (no padding), the selected cache rows are gathered by
bulk copies, and the E4M3 rows are read through FP16 MMAs. It serves
``dsv41_selected_attention_h16`` only; callers select it explicitly and a
missing build raises instead of falling back to FlashMLA.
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

H16_HEADS = 16
H16_ROW_BYTES = 584
_PAGE_ROWS = 64

_DEEP_GEMM = None
if current_platform().is_hopper and has_optional_package("deep_gemm"):
    prepare_cuda_toolkit_env()
    import deep_gemm as _deep_gemm

    if hasattr(_deep_gemm, "sm90_sparse_mla_decode_h16"):
        _DEEP_GEMM = _deep_gemm

# The most tile splits one row may use (the combine kernel merges any count).
_MAX_SPLITS = 8
_SM_COUNT: dict[int, int] = {}


def is_h16_decode_available() -> bool:
    """Whether the DeepGEMM build here carries the 16-head sparse decode kernel."""
    return _DEEP_GEMM is not None


def _sm_count(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    count = _SM_COUNT.get(index)
    if count is None:
        count = torch.cuda.get_device_properties(index).multi_processor_count
        _SM_COUNT[index] = count
    return count


def h16_num_splits(rows: int, sms: int) -> int:
    """Tile splits per row: about one CTA per SM, at most ``_MAX_SPLITS`` per row.

    A row has at most 10 tiles of 64 (2 SWA, 8 global), so more than 8 splits
    only adds partial traffic. Measured on H200 (132 SMs): 8 rows run best with
    8 splits, 32 rows with 4, 64 rows with 2 and 128 rows or more unsplit
    (the second CTA slot per SM is already used by the rows themselves).
    """
    return max(1, min(_MAX_SPLITS, round(sms / max(rows, 1))))


def _check_cache(cache: torch.Tensor, role: str) -> None:
    if (
        cache.ndim != 3
        or cache.dtype != torch.uint8
        or cache.shape[1] != _PAGE_ROWS
        or cache.shape[2] != H16_ROW_BYTES
        or cache.stride(1) != H16_ROW_BYTES
        or cache.stride(2) != 1
    ):
        raise ValueError(
            f"16-head decode {role} cache must be uint8 [pages, 64, {H16_ROW_BYTES}] "
            "with contiguous rows (the V4 cache format)"
        )
    if cache.stride(0) < _PAGE_ROWS * H16_ROW_BYTES or cache.stride(0) % 16:
        raise ValueError(f"16-head decode {role} page stride must be a multiple of 16")
    if cache.data_ptr() % 16:
        raise ValueError(f"16-head decode {role} cache base must be 16-byte aligned")


def _slots(slots: torch.Tensor, lens: torch.Tensor, rows: int, role: str):
    if (
        slots is None
        or lens is None
        or slots.ndim != 2
        or slots.shape[0] != rows
        or slots.shape[1] < 1
        or slots.dtype not in (torch.int32, torch.int64)
        or lens.shape != (rows,)
        or lens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            f"16-head decode {role} slots must be integer [tokens, capacity] with integer lengths [tokens]"
        )
    slots = slots.to(torch.int32)
    if slots.stride(1) != 1:
        slots = slots.contiguous()
    return slots, lens.to(torch.int32).contiguous()


@register_kernel(
    "attention",
    "dsv41_selected_attention_h16",
    name="deep_gemm_dsv41_selected_attention_h16",
    solution="deep_gemm",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 9),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
    priority=Priority.SPECIALIZED,
)
def deep_gemm_selected_attention_h16(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_slots: torch.Tensor,
    swa_lens: torch.Tensor,
    global_cache: torch.Tensor | None,
    global_slots: torch.Tensor | None,
    global_lens: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor | None,
    *,
    lse: torch.Tensor | None = None,
    rope: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None,
) -> torch.Tensor:
    """Joint SWA/global softmax with one zero-valued sink for 16 heads, returning BF16.

    ``q`` is BF16 ``[T, 16, 512]`` (rows may be strided; a view of padded
    queries works), values within the FP16 range. The caches, slots and
    lengths follow ``selected_attention``; the cache rows must be the V4
    format (584 bytes). ``attn_sink`` is FP32 ``[16]`` (a longer padded vector
    is read for its first 16 heads) or None. All-invalid selections return
    zero; a slot on a page at or past the cache's page count makes the kernel
    print it and trap (the CUDA context is lost; there is no clamping). LSE
    output is not provided (the DCP partial path keeps FlashMLA).

    ``rope`` is None, or ``(positions, query_table, output_table)`` with at
    least one table set: the kernel rotates the trailing 64 dims of each query
    head as it loads them (``query_table``, the forward cache; None when ``q``
    is already rotated) and of each output head as it writes it
    (``output_table``, the inverse cache; None to leave the output rotated),
    bit-equal to ``rope_inplace`` on the tensor. ``positions`` is integer
    ``[tokens]`` (negative padding uses table row 0, a position past the table
    traps on device); a table is FP32 ``[positions, 64]``, contiguous.
    """
    if _DEEP_GEMM is None:
        raise ImportError(
            "16-head sparse decode requires a DeepGEMM build with sm90_sparse_mla_decode_h16"
        )
    if lse is not None:
        raise ValueError("16-head decode does not return LSE")
    if q.ndim != 3 or q.shape[1:] != (H16_HEADS, 512) or q.dtype != torch.bfloat16:
        raise ValueError("16-head decode query must be BF16 [tokens, 16, 512]")
    rows = q.shape[0]
    if out is None:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    elif out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous():
        raise ValueError("out must be a contiguous BF16 tensor shaped like the query")
    if rows == 0:
        return out
    tensors = (swa_cache, swa_slots, swa_lens, global_cache, global_slots, global_lens)
    if any(t is not None and t.device != q.device for t in (*tensors, attn_sink)):
        raise ValueError("all selected-attention tensors must share the query device")
    _check_cache(swa_cache, "SWA")
    swa_slots, swa_lens = _slots(swa_slots, swa_lens, rows, "SWA")
    if (global_cache is None) != (global_slots is None) or (global_cache is None) != (
        global_lens is None
    ):
        raise ValueError("global cache, slots and lengths must be supplied together")
    if global_cache is not None:
        _check_cache(global_cache, "global")
        global_slots, global_lens = _slots(global_slots, global_lens, rows, "global")
    sink = None
    if attn_sink is not None:
        if attn_sink.dtype != torch.float32 or attn_sink.numel() < H16_HEADS:
            raise ValueError("attention sink must be FP32 with at least 16 heads")
        sink = attn_sink.reshape(-1)[:H16_HEADS].contiguous()
    rope_positions = query_table = output_table = None
    if rope is not None:
        rope_positions, query_table, output_table = rope
        tables = [t for t in (query_table, output_table) if t is not None]
        if (
            not tables
            or rope_positions.ndim != 1
            or rope_positions.shape[0] != rows
            or rope_positions.dtype not in (torch.int32, torch.int64)
            or rope_positions.stride(0) != 1
            or rope_positions.device != q.device
            or any(
                t.ndim != 2
                or t.shape[1] != 64
                or t.dtype != torch.float32
                or t.stride(0) != 64
                or t.stride(1) != 1
                or t.device != q.device
                or t.shape[0] != tables[0].shape[0]
                for t in tables
            )
        ):
            raise ValueError(
                "16-head decode RoPE needs contiguous integer positions [tokens] and "
                "contiguous FP32 tables [positions, 64] (at least one, equal sizes)"
            )
    splits = h16_num_splits(rows, _sm_count(q.device))
    partial_o = partial_ml = None
    if splits > 1:
        partial_o = torch.empty(
            (rows, splits, H16_HEADS, 512), dtype=torch.float32, device=q.device
        )
        partial_ml = torch.empty(
            (rows, splits, H16_HEADS, 2), dtype=torch.float32, device=q.device
        )
    # The page counts are runtime arguments (not part of the JIT key). The kernel traps with a
    # message on any slot on a page at or past them instead of reading outside the cache.
    _DEEP_GEMM.sm90_sparse_mla_decode_h16(
        q,
        out,
        swa_cache,
        swa_slots,
        swa_lens,
        swa_cache.shape[0],
        global_cache,
        global_slots,
        global_lens,
        None if global_cache is None else global_cache.shape[0],
        sink,
        float(softmax_scale),
        partial_o,
        partial_ml,
        splits,
        rope_positions,
        output_table,
        query_table,
    )
    return out
