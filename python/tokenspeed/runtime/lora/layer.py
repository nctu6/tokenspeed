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

"""The per-linear LoRA delta and the segment metadata it reads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.lora.triton import (
    lora_expand_prefill_fwd,
    lora_shrink_fwd,
)

# The slot of a request served by the base model.
NO_LORA_SLOT = -1


@dataclass
class LoraSegments:
    """Which rows use which adapter slot, in the kernels' sorted layout.

    Segment ``s`` is slot ``s``: rows ``permutation[seg_indptr[s] :
    seg_indptr[s + 1]]`` use adapter slot ``s``; base-model rows are in no
    segment. The tensors are views of one persistent device buffer,
    refilled in place before every forward, so a captured CUDA graph reads
    the current step's values. The launch grid is ``bs`` (the slot count,
    fixed) by ``max_len`` (the forward's row count, set from the input of
    each call), so it never depends on how many requests a batch holds:
    a graph captured for one request count replays for any other.
    """

    bs: int  # number of slots
    max_len: int  # rows of the current call; a bound on every segment
    seg_lens: torch.Tensor  # (num_slots,) int32
    seg_indptr: torch.Tensor  # (num_slots + 1,) int32
    weight_indices: torch.Tensor  # (num_slots,) int32: segment s uses slot s
    permutation: torch.Tensor  # (max_num_tokens,) int32: rows sorted by slot
    lora_ranks: torch.Tensor  # (num_slots,) int32
    scalings: torch.Tensor  # (num_slots,) float32; scaling is folded into B


class LoraLinear:
    """LoRA weights of one base linear for every adapter slot.

    Set as ``LinearBase.lora``. A fused linear (QKV, gate/up) holds one
    slice per sub-projection: slice ``i`` of slot ``s`` is
    ``A[s, i*rank : (i+1)*rank]`` and ``B[s, offsets[i] : offsets[i+1], :rank]``
    with ``rank = lora_ranks[s]``, the layout the shrink/expand kernels read.

    Args:
        segments: The manager's segment metadata, shared by every linear.
        slice_sizes: This rank's output width of each sub-projection.
        input_size: This rank's input width.
        max_rank: Largest adapter rank a slot holds.
        num_slots: Number of GPU-resident adapters.
        dtype: The base linear's activation dtype.
        device: Device of the base linear.
    """

    def __init__(
        self,
        *,
        segments: LoraSegments,
        slice_sizes: tuple[int, ...],
        input_size: int,
        max_rank: int,
        num_slots: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.segments = segments
        self.slice_sizes = slice_sizes
        self.input_size = input_size
        self.max_rank = max_rank
        offsets = [0]
        for size in slice_sizes:
            offsets.append(offsets[-1] + size)
        self.offsets = tuple(offsets)
        self.slice_offsets = torch.tensor(offsets, dtype=torch.int32, device=device)
        self.max_slice_size = max(slice_sizes)
        self.a = torch.zeros(
            (num_slots, len(slice_sizes) * max_rank, input_size),
            dtype=dtype,
            device=device,
        )
        self.b = torch.zeros(
            (num_slots, offsets[-1], max_rank), dtype=dtype, device=device
        )

    def write_slot(
        self,
        slot: int,
        rank: int,
        slices: list[tuple[torch.Tensor, torch.Tensor] | None],
    ) -> None:
        """Write one adapter's sub-projections into ``slot``.

        Args:
            slot: The slot to overwrite.
            rank: The adapter's rank (``lora_ranks[slot]``); a slice with a
                smaller rank is zero-padded up to it.
            slices: Per sub-projection ``(A, B)`` already sharded for this
                rank, ``A`` ``(r, input_size)`` and ``B`` ``(slice_size, r)``;
                ``None`` for a sub-projection the adapter leaves unchanged.
        """
        assert len(slices) == len(self.slice_sizes)
        self.a[slot].zero_()
        self.b[slot].zero_()
        for i, pair in enumerate(slices):
            if pair is None:
                continue
            a, b = pair
            r = a.shape[0]
            assert r <= rank <= self.max_rank
            assert a.shape == (r, self.input_size), (a.shape, self.input_size)
            assert b.shape == (self.slice_sizes[i], r), (b.shape, self.slice_sizes[i])
            self.a[slot, i * rank : i * rank + r].copy_(a)
            self.b[slot, self.offsets[i] : self.offsets[i + 1], :r].copy_(b)

    def add_delta(self, x: torch.Tensor, out: torch.Tensor) -> None:
        """Add every row's adapter delta to ``out`` in place.

        Args:
            x: The base linear's input on this rank, ``(..., input_size)``.
            out: The base linear's output on this rank, before any
                all-reduce, ``(..., sum(slice_sizes))``.
        """
        seg = self.segments
        if x.numel() == 0:
            return
        x2 = x.reshape(-1, self.input_size)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        if x2.dtype != self.a.dtype:
            raise TypeError(
                f"LoRA input dtype {x2.dtype} differs from adapter dtype {self.a.dtype}"
            )
        out2 = out.view(-1, self.offsets[-1])
        # Static within a captured graph: the padded row count.
        seg.max_len = x2.shape[0]
        lora_a = lora_shrink_fwd(x2, self.a, seg, stack_num=len(self.slice_sizes))
        lora_expand_prefill_fwd(
            lora_a,
            self.b,
            seg,
            self.slice_offsets,
            self.max_slice_size,
            base_output=out2,
        )
