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
"""Head-regrouped decode attention for replicated-KV V4.1 layers.

Under attention TP every rank holds ``H / W`` query heads of every decode row
(16 of 64 at TP=4) and the whole KV cache. FlashMLA's sparse decode kernel
works on 64 heads per row, so it pads those 16 heads to 64 and does four times
the MMA work. The regrouped layout gives each rank every head of ``T / W`` rows:
one all-to-all moves the queries, the kernel runs unpadded on its rows, and a
second all-to-all hands every rank its head block of all rows back. KV rows are
read through the replicated cache with the row's own slots, so no KV crosses
the group.
"""

import torch
from tokenspeed_kernel.ops.attention import dsv41

from tokenspeed.runtime.distributed.comm_ops import (
    all_gather,
    all_to_all_head_scatter,
    all_to_all_transpose,
)

# The kernel's native head count; the regrouped query must be exactly this wide.
KERNEL_HEADS = 64


def should_exchange_decode_heads(
    *, num_rows: int, local_heads: int, group_size: int, min_rows: int
) -> bool:
    """Whether a decode forward of ``num_rows`` rows runs head-regrouped.

    ``min_rows == 0`` is off. The row count is the captured graph's padded
    row count, so the decision is a function of the graph shape and never of
    live data. Rows must split evenly over the group and the group's heads
    must fill the kernel's 64 heads exactly (no padding is communicated).
    """
    return (
        min_rows > 0
        and group_size > 1
        and num_rows >= min_rows
        and num_rows % group_size == 0
        and local_heads * group_size == KERNEL_HEADS
    )


def rank_rows(num_rows: int, group_size: int, rank: int) -> slice:
    """The contiguous rows rank ``rank`` of the group attends."""
    count = num_rows // group_size
    return slice(rank * count, (rank + 1) * count)


def gather_decode_sink(
    attn_sink: torch.Tensor, group: tuple[int, ...], heads: int
) -> torch.Tensor:
    """The sinks of every rank's ``heads`` live heads, in rank order."""
    return all_gather(attn_sink[:heads].contiguous(), group, dim=0, backend=None)


def selected_decode_with_head_exchange(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_slots: torch.Tensor,
    swa_lens: torch.Tensor,
    global_cache: torch.Tensor | None,
    global_slots: torch.Tensor | None,
    global_lens: torch.Tensor | None,
    sink: torch.Tensor,
    schedule: object,
    *,
    softmax_scale: float,
    group: tuple[int, ...],
    heads: int,
) -> torch.Tensor:
    """Native paged decode on this rank's rows with all heads; returns ``[T, heads, 512]``.

    ``q`` is ``[T, >= heads, 512]``: this rank's ``heads`` live heads of every
    row, any kernel padding after them (never communicated). The slot and
    length tensors and the schedule describe only this rank's rows
    (``rank_rows``). ``sink`` is the FP32 sink of all ``W * heads`` heads in
    rank order (``gather_decode_sink``).
    """
    tokens = q.shape[0]
    world = len(group)
    counts = [tokens // world] * world
    local_q = all_to_all_transpose(
        q[:, :heads].reshape(tokens, heads * q.shape[-1]),
        group,
        counts,
        backend=None,
    ).reshape(counts[0], world * heads, q.shape[-1])
    output = dsv41.selected_attention(
        local_q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        sink,
        softmax_scale,
        None,
        256,
        schedule,
        None,
        None,
        lse=None,
    )
    return all_to_all_head_scatter(output, group, counts, backend=None)
