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

"""Resolve group page slots and copy live page-table rows."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tokenspeed_kernel._triton import tl, triton


@triton.jit
def resolve_group_slot(
    Table,
    position,
    request,
    table_rows,
    table_cols,
    row_stride,
    col_stride,
    ROWS: tl.constexpr,
    STRIDE: tl.constexpr,
    first_page,
    page_count,
):
    """The shared raw-position -> group-slot mapping, with explicit bounds."""
    logical = position // STRIDE
    column = logical // ROWS
    valid = (
        (position >= 0)
        & (request >= 0)
        & (request < table_rows)
        & (column >= 0)
        & (column < table_cols)
    )
    page = tl.load(
        Table + request * row_stride + column * col_stride, valid, other=-1
    ).to(tl.int64)
    valid &= (page >= first_page) & (page < page_count)
    return tl.where(valid, page * ROWS + logical % ROWS, -1)


# Table geometry follows the batch and pool bounds change on rebind; neither
# needs a new specialization when it hits 1 or a multiple of 16.
@triton.jit(
    do_not_specialize=["N", "TR", "TC", "TS0", "TS1", "page_count"],
    do_not_specialize_on_alignment=["Table"],
)
def _group_slots_kernel(
    P,
    R,
    Table,
    Out,
    N,
    W: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
    TR,
    TC,
    TS0,
    TS1,
    ROWS: tl.constexpr,
    STRIDE: tl.constexpr,
    first_page,
    page_count,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(P + i // W * PS0 + i % W * PS1, i < N, other=-1)
    req = tl.load(R + i // W * RS0 + i % W * RS1, i < N, other=-1)
    slot = resolve_group_slot(
        Table, pos, req, TR, TC, TS0, TS1, ROWS, STRIDE, first_page, page_count
    )
    tl.store(Out + i, slot, i < N)


def bounded_group_slots(
    positions: torch.Tensor,
    requests: torch.Tensor,
    table: torch.Tensor,
    rows_per_page: int,
    entry_stride: int,
    first_page: int,
    page_count: int,
) -> torch.Tensor:
    """Map equal-shaped 1-D/2-D positions and requests into int64 group slots.

    Supports strided inputs, including broadcast request rows. Table entries
    outside [first_page, page_count), invalid coordinates, and negative positions
    resolve to -1. The output has positions.shape; no cache bytes are accessed.
    """
    if positions.shape != requests.shape or positions.ndim not in (1, 2):
        raise ValueError("positions and requests require equal 1-D/2-D shapes")
    if rows_per_page <= 0 or entry_stride <= 0:
        raise ValueError("group row geometry must be positive")
    if not positions.is_cuda:
        logical = positions.to(torch.int64) // entry_stride
        col = logical // rows_per_page
        if not table.numel():
            return torch.full_like(positions, -1, dtype=torch.int64)
        page = table[
            requests.clamp(0, table.shape[0] - 1), col.clamp(0, table.shape[1] - 1)
        ].to(torch.int64)
        valid = (
            (positions >= 0)
            & (requests >= 0)
            & (requests < table.shape[0])
            & (col < table.shape[1])
            & (page >= first_page)
            & (page < page_count)
        )
        return (page * rows_per_page + logical % rows_per_page).masked_fill(~valid, -1)
    out = torch.empty(positions.shape, dtype=torch.int64, device=positions.device)
    if positions.numel():
        p = positions[:, None] if positions.ndim == 1 else positions
        r = requests[:, None] if requests.ndim == 1 else requests
        _group_slots_kernel[(triton.cdiv(positions.numel(), 256),)](
            p,
            r,
            table,
            out,
            positions.numel(),
            p.shape[1],
            *p.stride(),
            *r.stride(),
            *table.shape,
            *table.stride(),
            rows_per_page,
            entry_stride,
            first_page,
            page_count,
            BLOCK=256,
        )
    return out


# Columns per load, and about how many programs a copy launches in all.
_COPY_BLOCK = 1024
_COPY_PROGRAMS = 8192
# Tables one fused launch can copy: the kernel takes each as pointer arguments.
MAX_FUSED_TABLES = 4


@triton.jit
def _copy_table_row(
    Source,
    Out,
    live_rows,
    source_cols,
    source_stride,
    out_rows,
    out_cols,
    out_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row < out_rows:
        source = Source + row.to(tl.int64) * source_stride
        out = Out + row.to(tl.int64) * out_stride
        live = row < live_rows
        # A row's programs stride over its blocks: a capacity-wide table (the
        # max model length) needs no program per block.
        for block in range(
            tl.program_id(1), tl.cdiv(out_cols, BLOCK), tl.num_programs(1)
        ):
            col = block * BLOCK + tl.arange(0, BLOCK)
            value = tl.load(source + col, live & (col < source_cols), other=0)
            tl.store(out + col, value, col < out_cols)


# Table geometry and the live row count follow the batch; none of them needs a
# new specialization when it hits 1 or a multiple of 16.
@triton.jit(
    do_not_specialize=[
        "live_rows",
        "source_cols0",
        "source_stride0",
        "out_rows0",
        "out_cols0",
        "out_stride0",
        "source_cols1",
        "source_stride1",
        "out_rows1",
        "out_cols1",
        "out_stride1",
        "source_cols2",
        "source_stride2",
        "out_rows2",
        "out_cols2",
        "out_stride2",
        "source_cols3",
        "source_stride3",
        "out_rows3",
        "out_cols3",
        "out_stride3",
    ],
    do_not_specialize_on_alignment=["Source0", "Source1", "Source2", "Source3"],
)
def _copy_page_tables_kernel(
    Source0,
    Out0,
    source_cols0,
    source_stride0,
    out_rows0,
    out_cols0,
    out_stride0,
    Source1,
    Out1,
    source_cols1,
    source_stride1,
    out_rows1,
    out_cols1,
    out_stride1,
    Source2,
    Out2,
    source_cols2,
    source_stride2,
    out_rows2,
    out_cols2,
    out_stride2,
    Source3,
    Out3,
    source_cols3,
    source_stride3,
    out_rows3,
    out_cols3,
    out_stride3,
    live_rows,
    BLOCK: tl.constexpr,
):
    # Grid axis 2 picks the table; unused slots are never launched.
    table = tl.program_id(2)
    if table == 0:
        _copy_table_row(
            Source0,
            Out0,
            live_rows,
            source_cols0,
            source_stride0,
            out_rows0,
            out_cols0,
            out_stride0,
            BLOCK,
        )
    elif table == 1:
        _copy_table_row(
            Source1,
            Out1,
            live_rows,
            source_cols1,
            source_stride1,
            out_rows1,
            out_cols1,
            out_stride1,
            BLOCK,
        )
    elif table == 2:
        _copy_table_row(
            Source2,
            Out2,
            live_rows,
            source_cols2,
            source_stride2,
            out_rows2,
            out_cols2,
            out_stride2,
            BLOCK,
        )
    else:
        _copy_table_row(
            Source3,
            Out3,
            live_rows,
            source_cols3,
            source_stride3,
            out_rows3,
            out_cols3,
            out_stride3,
            BLOCK,
        )


def _check_table_pair(source: torch.Tensor, out: torch.Tensor, live_rows: int) -> None:
    if source.dtype != torch.int32 or out.dtype != torch.int32:
        raise ValueError("page tables must be int32")
    if source.stride(1) != 1 or out.stride(1) != 1:
        raise ValueError("page table columns must be contiguous")
    if (
        not 0 <= live_rows <= min(source.shape[0], out.shape[0])
        or source.shape[1] > out.shape[1]
    ):
        raise ValueError("page table copy exceeds capacity")


def copy_page_tables(
    sources: Sequence[torch.Tensor], outs: Sequence[torch.Tensor], live_rows: int
) -> None:
    """Copy live rows into persistent tables in one launch per ``MAX_FUSED_TABLES``.

    Each ``sources[i]``/``outs[i]`` pair follows :func:`copy_page_table`: int32
    matrices with unit column stride, ``outs[i]`` overwritten in full (live rows
    first, then zeros) so stale cache pages cannot leak into a later batch, the
    sources never changed and never aliasing an out.

    Args:
        sources: One int32 matrix per table, ``[rows, source_cols]``.
        outs: The persistent destination of each source, ``[out_rows,
            out_cols]`` with ``out_cols >= source_cols``; tables may differ in
            shape.
        live_rows: Leading rows copied from every source, at most the rows of
            each source and out.

    Returns:
        None.
    """
    if len(sources) != len(outs):
        raise ValueError("every page table needs one destination")
    for source, out in zip(sources, outs):
        _check_table_pair(source, out, live_rows)
    if not outs:
        return
    if not outs[0].is_cuda:
        for source, out in zip(sources, outs):
            out.zero_()
            out[:live_rows, : source.shape[1]].copy_(source[:live_rows])
        return
    for start in range(0, len(outs), MAX_FUSED_TABLES):
        srcs = sources[start : start + MAX_FUSED_TABLES]
        dsts = outs[start : start + MAX_FUSED_TABLES]
        rows = max(out.shape[0] for out in dsts)
        columns = max(out.shape[1] for out in dsts)
        if not rows or not columns:
            continue
        programs = min(
            triton.cdiv(columns, _COPY_BLOCK), max(1, triton.cdiv(_COPY_PROGRAMS, rows))
        )
        # Unused slots repeat the first table with zero extent; the grid never
        # reaches them.
        pad = MAX_FUSED_TABLES - len(dsts)
        args = []
        for source, out in (*zip(srcs, dsts), *[(srcs[0], dsts[0])] * pad):
            args += [
                source,
                out,
                source.shape[1],
                source.stride(0),
                out.shape[0],
                out.shape[1],
                out.stride(0),
            ]
        _copy_page_tables_kernel[(rows, programs, len(dsts))](
            *args, live_rows, BLOCK=_COPY_BLOCK
        )


def copy_page_table(source: torch.Tensor, out: torch.Tensor, live_rows: int) -> None:
    """Copy live rows into a persistent table, clearing padding and unused columns.

    source/out are int32 matrices with unit column stride. out may have a larger
    capacity; its entire extent is overwritten so stale cache pages cannot leak
    into a subsequent batch. The source is never changed and may not alias out.
    """
    copy_page_tables([source], [out], live_rows)
