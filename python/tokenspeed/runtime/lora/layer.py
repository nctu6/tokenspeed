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

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.lora.triton import (
    lora_expand_prefill_fwd,
    lora_shrink_fwd,
)
from tokenspeed_kernel.ops.moe_lora.triton import RoutedLora
from torch import nn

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
    row_slots: torch.Tensor  # (max_num_tokens,) int32: slot of each row, -1 base

    def narrow(self, keep_rows: torch.Tensor) -> None:
        """Make every later call of this forward see rows ``keep_rows`` only.

        A model that drops rows partway through a forward (DeepSeek V4.1's
        CED decoder layers keep each request's tail) calls this where it
        drops them: row ``i`` of later inputs is row ``keep_rows[i]`` of
        the forward. The metadata is rewritten in place with device ops (no
        host sync, graph-capturable) on the current stream, after the calls
        that read the full layout, and the next ``prepare`` refills it.

        Args:
            keep_rows: ``(k,)`` int64 indices of the kept rows, in the order
                later inputs hold them.
        """
        sub = self.row_slots.index_select(0, keep_rows)
        k = sub.shape[0]
        # Base rows sort last, past every slot's segment, as in prepare.
        key = torch.where(sub >= 0, sub, self.bs).long()
        counts = torch.zeros(self.bs + 1, dtype=torch.int32, device=sub.device)
        counts.scatter_add_(0, key, torch.ones_like(sub))
        self.seg_lens.copy_(counts[: self.bs])
        self.seg_indptr[1:].copy_(counts[: self.bs].cumsum(0))
        self.permutation[:k].copy_(torch.argsort(key, stable=True))
        self.row_slots[:k].copy_(sub)
        self.row_slots[k:].fill_(NO_LORA_SLOT)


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


class LoraExperts:
    """LoRA weights of one routed-MoE layer's experts for every slot.

    Set as ``MoELayer.lora``; the layer then runs the Triton BF16 or FP8
    experts with per-route deltas (``triton_bf16_moe_lora_apply`` /
    ``triton_fp8_moe_lora_apply``). Slot ``s``, expert ``e`` is weight group
    ``s * num_experts + e``; the rank is padded to a power of two (at least
    16) for the kernel, and gate/up rows follow the layer's ``w13_weight``
    layout (gate in ``[0, n)``, up in ``[P, P + n)``, ``P`` the padded
    intermediate size per partition, ``n`` this rank's rows).

    Under MoE tensor parallelism each rank holds the gate/up rows and down
    columns of its partition, as the loader shards the experts: rank ``t``
    covers intermediate rows ``[t * P, min((t + 1) * P, I))``. The down
    deltas of the ranks add up in the layer's all-reduce, like its outputs.

    Args:
        row_slots: The manager's per-row slot buffer.
        num_slots: Number of GPU-resident adapters.
        num_experts: Experts of the layer (no expert parallelism).
        hidden_size: Layer hidden size.
        intermediate_size: ``P``, the padded intermediate size per partition.
        tp_rank: This rank's MoE tensor-parallel index.
        tp_size: MoE tensor-parallel size.
        max_rank: Largest adapter rank a slot holds.
        dtype: Activation dtype.
        device: Layer device.
    """

    def __init__(
        self,
        *,
        row_slots: torch.Tensor,
        num_slots: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        tp_rank: int,
        tp_size: int,
        max_rank: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        rank = max(16, 1 << (max_rank - 1).bit_length())
        groups = num_slots * num_experts
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.tp_rank = tp_rank
        self.tp_size = tp_size

        def zeros(*shape):
            return torch.zeros(shape, dtype=dtype, device=device)

        self.routed = RoutedLora(
            row_slots=row_slots,
            num_slots=num_slots,
            gate_up_a=zeros(groups, rank, hidden_size),
            gate_up_b=zeros(groups, 2 * intermediate_size, rank),
            down_a=zeros(groups, rank, intermediate_size),
            down_b=zeros(groups, hidden_size, rank),
        )

    def write_slot(
        self,
        slot: int,
        gate_up: tuple[torch.Tensor, torch.Tensor] | None,
        down: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Write one adapter's expert deltas into ``slot``.

        Args:
            slot: The slot to overwrite.
            gate_up: ``(A (E, r, hidden), B (E, 2 * I, r))`` over the full
                intermediate size ``I``, gate rows first, or None.
            down: ``(A (E, r, I), B (E, hidden, r))``, or None.
        """
        e = self.num_experts
        groups = slice(slot * e, (slot + 1) * e)
        lora = self.routed
        for t in (lora.gate_up_a, lora.gate_up_b, lora.down_a, lora.down_b):
            t[groups].zero_()
        padded = self.intermediate_size
        start = self.tp_rank * padded
        if gate_up is not None:
            a, b = gate_up
            r, inter = a.shape[1], b.shape[1] // 2
            stop = min(start + padded, inter)
            n = max(stop - start, 0)
            lora.gate_up_a[groups, :r].copy_(a)
            lora.gate_up_b[groups, :n, :r].copy_(b[:, start:stop])
            lora.gate_up_b[groups, padded : padded + n, :r].copy_(
                b[:, inter + start : inter + stop]
            )
        if down is not None:
            a, b = down
            r, inter = a.shape[1], a.shape[2]
            stop = min(start + padded, inter)
            n = max(stop - start, 0)
            lora.down_a[groups, :r, :n].copy_(a[:, :, start:stop])
            lora.down_b[groups, :, :r].copy_(b)


class EncoderLora:
    """Adapter selection for a model's eager encoder towers (a vision tower).

    An encoder call covers the items of requests that share one adapter
    (the multimodal embedder groups them), so its linears apply a single
    slot to every row: :meth:`active` selects it for the call.

    Args:
        slot_of_id: Adapter id -> GPU slot, for every loaded adapter.
    """

    def __init__(self, slot_of_id: dict[int, int]) -> None:
        self.slot_of_id = dict(slot_of_id)
        self.slot: int = NO_LORA_SLOT
        self.linears: dict[str, EncoderLoraLinear] = {}

    @contextmanager
    def active(self, lora_id: int):
        """Run the encoder calls inside with adapter ``lora_id`` (0 = base)."""
        if lora_id != 0 and lora_id not in self.slot_of_id:
            raise KeyError(f"LoRA adapter id {lora_id} is not loaded")
        if self.slot != NO_LORA_SLOT:
            raise RuntimeError("encoder LoRA calls do not nest")
        self.slot = NO_LORA_SLOT if lora_id == 0 else self.slot_of_id[lora_id]
        try:
            yield
        finally:
            self.slot = NO_LORA_SLOT


class EncoderLoraLinear:
    """LoRA weights of one plain ``nn.Linear`` of an encoder tower.

    Installed as a forward hook that adds ``B[s] @ (A[s] @ x)`` for the
    owner's active slot ``s``; the base output is untouched when the slot is
    the base model or the slot's adapter does not adapt this linear.

    Args:
        owner: The model's :class:`EncoderLora`.
        linear: The adapted linear.
        max_rank: Largest adapter rank a slot holds.
        num_slots: Number of GPU-resident adapters.
    """

    def __init__(
        self, *, owner: EncoderLora, linear: nn.Linear, max_rank: int, num_slots: int
    ) -> None:
        weight = linear.weight
        self.owner = owner
        self.a = torch.zeros(
            num_slots,
            max_rank,
            linear.in_features,
            dtype=weight.dtype,
            device=weight.device,
        )
        self.b = torch.zeros(
            num_slots,
            linear.out_features,
            max_rank,
            dtype=weight.dtype,
            device=weight.device,
        )
        self.adapted = [False] * num_slots
        self.handle = linear.register_forward_hook(self._add_delta)

    def write_slot(
        self, slot: int, weights: tuple[torch.Tensor, torch.Tensor] | None
    ) -> None:
        """Load slot ``slot``: ``(A, B)`` with scaling in B, or None."""
        self.a[slot].zero_()
        self.b[slot].zero_()
        self.adapted[slot] = weights is not None
        if weights is not None:
            a, b = weights
            rank = a.shape[0]
            self.a[slot, :rank].copy_(a)
            self.b[slot, :, :rank].copy_(b)

    def _add_delta(self, module, inputs, output):
        slot = self.owner.slot
        if slot == NO_LORA_SLOT or not self.adapted[slot]:
            return output
        x = inputs[0]
        return output + (x @ self.a[slot].T) @ self.b[slot].T


class LoraRowsHost:
    """Mixin for a module that drops rows of the forward it runs in.

    Every LoRA call after the drop must see only the kept rows: the module
    calls ``narrow_lora_rows(keep_rows)`` where it drops them.
    ``lora_segments`` is an instance field the module initializes to None
    and the :class:`LoraManager` sets to its segments.
    """

    lora_segments: LoraSegments | None

    def narrow_lora_rows(self, keep_rows: torch.Tensor) -> None:
        if self.lora_segments is not None:
            self.lora_segments.narrow(keep_rows)


class EncoderLoraHost:
    """Mixin for a model whose eager encoder towers take LoRA.

    The plain ``nn.Linear`` layers under ``lora_encoder_prefixes`` are LoRA
    targets; the model runs its encoder inside ``encoder_lora.active(id)``
    (an instance field the model initializes to None and the
    :class:`LoraManager` sets).
    """

    lora_encoder_prefixes: tuple[str, ...] = ()
