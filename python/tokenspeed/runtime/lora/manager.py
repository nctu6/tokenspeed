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

"""Adapter slots, PEFT-name resolution, and per-forward segment metadata."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    DPColumnParallelLinear,
    DPRowParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.lora.adapter import LoraAdapter, load_peft_adapter
from tokenspeed.runtime.lora.layer import NO_LORA_SLOT, LoraLinear, LoraSegments
from tokenspeed.runtime.utils import get_colorful_logger

logger = get_colorful_logger(__name__)

# Hugging Face projections the common fused linears pack, as
# ``(fused name, HF name, shard id)``; used when a model defines no table.
DEFAULT_STACKED_PARAMS: tuple[tuple[str, str, int | str], ...] = (
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
)
_QKV_SHARD = {"q": 0, "k": 1, "v": 2}


@dataclass(frozen=True)
class _Target:
    """Where one adapted HF module lands: a base linear and its slice."""

    module_name: str
    slice_index: int


def _slice_layout(module: LinearBase) -> tuple[tuple[int, ...], int]:
    """This rank's (output width per sub-projection, input width)."""
    if isinstance(module, (DPColumnParallelLinear, DPRowParallelLinear)):
        raise NotImplementedError(f"LoRA on {type(module).__name__} ({module.prefix})")
    if module.interleave_linear_and_gate:
        raise NotImplementedError(
            f"LoRA on {module.prefix}: interleaved linear/gate weights"
        )
    if isinstance(module, QKVParallelLinear):
        q = module.num_heads * module.head_size
        kv = module.num_kv_heads * module.head_size
        return (q, kv, kv), module.input_size
    if isinstance(module, ColumnParallelLinear):
        if module.use_presharded_weights:
            raise NotImplementedError(f"LoRA on {module.prefix}: presharded weights")
        return tuple(module.output_partition_sizes), module.input_size
    if isinstance(module, RowParallelLinear):
        if module.use_presharded_weights:
            raise NotImplementedError(f"LoRA on {module.prefix}: presharded weights")
        return (module.output_size,), module.input_size_per_partition
    if isinstance(module, ReplicatedLinear):
        return (module.output_size,), module.input_size
    raise NotImplementedError(f"LoRA on {type(module).__name__} ({module.prefix})")


def _shard(module: LinearBase, slice_index: int, a: torch.Tensor, b: torch.Tensor):
    """Cut a full ``(A, B)`` pair down to this rank's part of the linear."""
    if isinstance(module, QKVParallelLinear):
        if slice_index == 0:
            size, shard = module.num_heads * module.head_size, module.tp_rank
        else:
            size = module.num_kv_heads * module.head_size
            shard = module.tp_rank // module.num_kv_head_replicas
        return a, b[shard * size : (shard + 1) * size]
    if isinstance(module, ColumnParallelLinear):
        size = module.output_partition_sizes[slice_index]
        return a, b[module.tp_rank * size : (module.tp_rank + 1) * size]
    if isinstance(module, RowParallelLinear):
        # Each rank adds B @ (A_r @ x_r) to its partial sum; the all-reduce
        # that sums the base output sums the delta too.
        size = module.input_size_per_partition
        return a[:, module.tp_rank * size : (module.tp_rank + 1) * size], b
    return a, b


def _full_slice_sizes(module: LinearBase) -> tuple[int, ...]:
    """The unsharded output width of each sub-projection."""
    if isinstance(module, QKVParallelLinear):
        return (
            module.total_num_heads * module.head_size,
            module.total_num_kv_heads * module.head_size,
            module.total_num_kv_heads * module.head_size,
        )
    if isinstance(module, ColumnParallelLinear):
        return tuple(module.output_sizes)
    return (module.output_size,)


class LoraManager:
    """GPU-resident LoRA adapters of one model and their per-step segments.

    Every base linear an adapter targets gets a :class:`LoraLinear`; the
    linear adds the delta inside its own forward, so no model code changes.
    Adapter ids are 1-based in load order; 0 selects the base model.

    Args:
        model: The loaded target model.
        adapters: Adapters to make resident, one GPU slot each.
        num_slots: GPU slots; at least ``len(adapters)``.
        max_rank: Largest rank a slot holds; at least every adapter's rank.
        max_num_segments: Most requests one forward carries.
        stacked_params: The model's ``(fused, HF name, shard id)`` table.
        device: Model device.
    """

    def __init__(
        self,
        *,
        model: nn.Module,
        adapters: Sequence[LoraAdapter],
        num_slots: int,
        max_rank: int,
        max_num_segments: int,
        stacked_params: Sequence[tuple[str, str, int | str]],
        device: torch.device,
    ) -> None:
        if len(adapters) > num_slots:
            raise ValueError(
                f"{len(adapters)} LoRA adapters exceed --max-loras {num_slots}"
            )
        names = [adapter.name for adapter in adapters]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate LoRA adapter names: {names}")
        for adapter in adapters:
            if adapter.rank > max_rank:
                raise ValueError(
                    f"LoRA adapter {adapter.name!r} has rank {adapter.rank} "
                    f"> --max-lora-rank {max_rank}"
                )
        self.num_slots = num_slots
        self.max_rank = max_rank
        self.capacity = max_num_segments
        self.device = device
        self.adapter_ids: dict[str, int] = {
            adapter.name: i + 1 for i, adapter in enumerate(adapters)
        }
        # Adapter id -> slot; every loaded adapter stays resident.
        self._slot_of_id: dict[int, int] = {i + 1: i for i in range(len(adapters))}

        cap = max_num_segments
        # seg_lens | seg_indptr | weight_indices in one buffer: one H2D copy.
        self._meta = torch.zeros(3 * cap + 1, dtype=torch.int32, device=device)
        self._meta[2 * cap + 1 :].fill_(NO_LORA_SLOT)
        self._all_base = True
        self.segments = LoraSegments(
            bs=0,
            max_len=0,
            seg_lens=self._meta[:cap],
            seg_indptr=self._meta[cap : 2 * cap + 1],
            weight_indices=self._meta[2 * cap + 1 :],
            lora_ranks=torch.tensor(
                [a.rank for a in adapters] + [0] * (num_slots - len(adapters)),
                dtype=torch.int32,
                device=device,
            ),
            scalings=torch.ones(num_slots, dtype=torch.float32, device=device),
        )

        linears = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, LinearBase)
        }
        resolved = [
            {hf: self._resolve(hf, linears, stacked_params) for hf in adapter.modules}
            for adapter in adapters
        ]
        self.linears: dict[str, LoraLinear] = {}
        for name in sorted({t.module_name for r in resolved for t in r.values()}):
            module = linears[name]
            if module.lora is not None:
                raise RuntimeError(f"{name} already has LoRA weights attached")
            slice_sizes, input_size = _slice_layout(module)
            lora = LoraLinear(
                segments=self.segments,
                slice_sizes=slice_sizes,
                input_size=input_size,
                max_rank=max_rank,
                num_slots=num_slots,
                # The activation dtype, also for a quantized weight.
                dtype=module.params_dtype,
                device=device,
            )
            module.lora = lora
            self.linears[name] = lora
        for slot, (adapter, targets) in enumerate(zip(adapters, resolved, strict=True)):
            self._write_adapter(slot, adapter, targets, linears)

    @staticmethod
    def _resolve(
        hf_module: str,
        linears: dict[str, LinearBase],
        stacked_params: Sequence[tuple[str, str, int | str]],
    ) -> _Target:
        """Find the base linear (and slice) a PEFT module path adapts.

        The leaf is mapped through the stacked table (``q_proj`` ->
        ``qkv_proj`` slice 0); the parent path is matched against our module
        names by the longest common suffix, which absorbs checkpoint
        namespaces such as ``model.language_model.`` that loaders remap.
        """
        parent, _, leaf = hf_module.rpartition(".")
        candidates = [(leaf, 0)]
        for fused, hf_name, shard in stacked_params:
            if leaf == hf_name:
                index = _QKV_SHARD[shard] if isinstance(shard, str) else int(shard)
                candidates.insert(0, (fused, index))
        best: list[tuple[int, str, int]] = []
        best_score = 0
        hf_parts = parent.split(".")
        for leaf_name, index in candidates:
            for name in linears:
                our_parent, _, our_leaf = name.rpartition(".")
                if our_leaf != leaf_name:
                    continue
                parts = our_parent.split(".")
                score = 0
                while (
                    score < min(len(parts), len(hf_parts))
                    and parts[-1 - score] == hf_parts[-1 - score]
                ):
                    score += 1
                if score > best_score:
                    best, best_score = [(score, name, index)], score
                elif score == best_score and score > 0:
                    best.append((score, name, index))
        # The match must reach past the layer index (``layers.<n>``).
        if not best or not any(
            p.isdigit() for p in hf_parts[len(hf_parts) - best_score :]
        ):
            raise ValueError(f"LoRA module {hf_module!r} matches no linear layer")
        if len({name for _, name, _ in best}) != 1:
            raise ValueError(
                f"LoRA module {hf_module!r} is ambiguous: "
                f"{sorted({name for _, name, _ in best})}"
            )
        _, name, index = best[0]
        return _Target(module_name=name, slice_index=index)

    def _write_adapter(
        self,
        slot: int,
        adapter: LoraAdapter,
        targets: dict[str, _Target],
        linears: dict[str, LinearBase],
    ) -> None:
        per_module: dict[str, list] = {}
        for hf_module, target in targets.items():
            module = linears[target.module_name]
            full = _full_slice_sizes(module)
            weights = adapter.modules[hf_module]
            if weights.a.shape[1] != module.input_size:
                raise ValueError(
                    f"LoRA {adapter.name}: {hf_module} A has input width "
                    f"{weights.a.shape[1]}, {target.module_name} has {module.input_size}"
                )
            if weights.b.shape[0] != full[target.slice_index]:
                raise ValueError(
                    f"LoRA {adapter.name}: {hf_module} B has output width "
                    f"{weights.b.shape[0]}, {target.module_name} slice "
                    f"{target.slice_index} has {full[target.slice_index]}"
                )
            slices = per_module.setdefault(target.module_name, [None] * len(full))
            if slices[target.slice_index] is not None:
                raise ValueError(
                    f"LoRA {adapter.name}: two modules map to {target.module_name} "
                    f"slice {target.slice_index}"
                )
            slices[target.slice_index] = _shard(
                module, target.slice_index, weights.a, weights.b
            )
        for name, lora in self.linears.items():
            slices = per_module.get(name, [None] * len(lora.slice_sizes))
            lora.write_slot(
                slot,
                adapter.rank,
                [
                    (
                        None
                        if pair is None
                        else (pair[0].to(lora.a.dtype), pair[1].to(lora.b.dtype))
                    )
                    for pair in slices
                ],
            )

    def adapter_id(self, name: str) -> int:
        """The id requests use for adapter ``name``."""
        try:
            return self.adapter_ids[name]
        except KeyError:
            raise KeyError(
                f"unknown LoRA adapter {name!r}; loaded: {sorted(self.adapter_ids)}"
            ) from None

    def prepare(self, lora_ids: Sequence[int], input_lengths: Sequence[int]) -> None:
        """Refill the segment metadata for one forward, in row order.

        Args:
            lora_ids: Each request's adapter id, 0 for the base model.
            input_lengths: Each request's row count in this forward.
        """
        n = len(lora_ids)
        if n != len(input_lengths):
            raise ValueError(f"{n} adapter ids for {len(input_lengths)} requests")
        if n > self.capacity:
            raise ValueError(
                f"{n} requests exceed the LoRA segment capacity {self.capacity}"
            )
        slots = []
        for lora_id in lora_ids:
            if lora_id == 0:
                slots.append(NO_LORA_SLOT)
            elif lora_id in self._slot_of_id:
                slots.append(self._slot_of_id[lora_id])
            else:
                raise KeyError(f"LoRA adapter id {lora_id} is not loaded")
        all_base = all(slot == NO_LORA_SLOT for slot in slots)
        if all_base and self._all_base:
            # Every kernel already skips every segment.
            return
        cap = self.capacity
        host = torch.empty(3 * cap + 1, dtype=torch.int32, pin_memory=True)
        host[:n] = torch.as_tensor(list(input_lengths), dtype=torch.int32)
        host[n:cap] = 0
        indptr = host[cap : 2 * cap + 1]
        indptr[0] = 0
        torch.cumsum(host[:cap], dim=0, out=indptr[1:])
        host[2 * cap + 1 : 2 * cap + 1 + n] = torch.as_tensor(slots, dtype=torch.int32)
        host[2 * cap + 1 + n :] = NO_LORA_SLOT
        # A fresh pinned buffer per step: the caching host allocator keeps
        # it alive until the copy runs, so overlapped steps cannot race it.
        self._meta.copy_(host, non_blocking=True)
        self._all_base = all_base

    def clear(self) -> None:
        """Mark every segment as base model (before dummy or captured forwards)."""
        self._meta.zero_()
        self.segments.weight_indices.fill_(NO_LORA_SLOT)
        self._all_base = True

    def set_launch_bounds(
        self, *, num_requests: int, num_tokens: int, decode: bool
    ) -> None:
        """Size the kernels' launch grid for one forward.

        Args:
            num_requests: Requests (segments) the forward carries, padded
                ones included.
            num_tokens: Rows the forward carries, padding included.
            decode: Whether every request carries the same number of rows
                (decode), so one request's rows are ``num_tokens / num_requests``.
        """
        if num_requests > self.capacity:
            raise ValueError(
                f"{num_requests} requests exceed the LoRA segment capacity {self.capacity}"
            )
        self.segments.bs = num_requests
        if num_requests == 0:
            self.segments.max_len = 0
        elif decode:
            self.segments.max_len = -(-num_tokens // num_requests)
        else:
            self.segments.max_len = num_tokens


def load_lora_manager(
    *,
    model: nn.Module,
    lora_modules: Sequence[tuple[str, str]],
    max_loras: int | None,
    max_lora_rank: int | None,
    max_num_segments: int,
    stacked_params: Sequence[tuple[str, str, int | str]],
    device: torch.device,
) -> LoraManager:
    """Load ``(name, path)`` PEFT adapters onto ``model``.

    Args:
        model: The loaded target model.
        lora_modules: Adapters in id order (id 1 first).
        max_loras: GPU slots; None for one per adapter.
        max_lora_rank: Largest slot rank; None for the largest adapter rank.
        max_num_segments: Most requests one forward carries.
        stacked_params: The model's fused-projection table; empty for
            :data:`DEFAULT_STACKED_PARAMS`.
        device: Model device.
    """
    adapters = [load_peft_adapter(name, path) for name, path in lora_modules]
    manager = LoraManager(
        model=model,
        adapters=adapters,
        num_slots=len(adapters) if max_loras is None else max_loras,
        max_rank=(
            max(a.rank for a in adapters) if max_lora_rank is None else max_lora_rank
        ),
        max_num_segments=max_num_segments,
        stacked_params=stacked_params or DEFAULT_STACKED_PARAMS,
        device=device,
    )
    for adapter in adapters:
        logger.info(
            f"LoRA adapter {adapter.name!r} (id {manager.adapter_id(adapter.name)}, "
            f"rank {adapter.rank}) from {adapter.path}: {len(adapter.modules)} modules"
        )
    logger.info(f"LoRA deltas attached to {len(manager.linears)} linear layers")
    return manager
