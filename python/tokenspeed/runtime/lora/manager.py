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

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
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
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.lora.adapter import LoraAdapter, load_peft_adapter
from tokenspeed.runtime.lora.layer import (
    NO_LORA_SLOT,
    EncoderLora,
    EncoderLoraHost,
    EncoderLoraLinear,
    LoraExperts,
    LoraLinear,
    LoraRowsHost,
    LoraSegments,
)
from tokenspeed.runtime.utils import get_colorful_logger

logger = get_colorful_logger(__name__)

# Pinned staging buffers for the segment metadata; more than the forwards
# overlap scheduling keeps in flight, so waiting on a slot's last copy
# never stalls the CPU in steady state.
_STAGING_SLOTS = 4

# A stacked-params shard id: a QKV letter, a slice index, or the slices one
# HF module spans (Qwen3.5's in_proj_qkv covers in_proj_qkvz slices 0-2).
ShardId = int | str | tuple[int, ...]

# Hugging Face projections the common fused linears pack, as
# ``(fused name, HF name, shard id)``; used when a model defines no table.
DEFAULT_STACKED_PARAMS: tuple[tuple[str, str, ShardId], ...] = (
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
)
_QKV_SHARD = {"q": 0, "k": 1, "v": 2}


@dataclass(frozen=True)
class _Target:
    """Where one adapted HF module lands: a base linear and its slices."""

    module_name: str
    slice_indices: tuple[int, ...]


def _slice_indices(shard: ShardId) -> tuple[int, ...]:
    if isinstance(shard, str):
        return (_QKV_SHARD[shard],)
    if isinstance(shard, tuple):
        return tuple(int(i) for i in shard)
    return (int(shard),)


# Path components a checkpoint may carry that our module tree drops (the
# HF side) or adds as an outer wrapper (ours). Anything else must match.
_HF_NAMESPACES = frozenset(
    {"model", "language_model", "text_model", "self_attn", "vision_model"}
)
_OUR_WRAPPERS = frozenset({"model", "language_model", "text_model"})


def _align(ours: list[str], hf: list[str]) -> int | None:
    """Score how well our parent path matches an HF one, None for no match.

    Components are matched from the end. An HF component may be skipped
    only if it is a namespace (:data:`_HF_NAMESPACES`); once the HF path is
    used up, our remaining leading components must be wrappers. Every
    layer index must match. The score is the number of matched components.
    """
    i, j, matched = len(ours) - 1, len(hf) - 1, 0
    while i >= 0 and j >= 0:
        if ours[i] == hf[j]:
            matched, i, j = matched + 1, i - 1, j - 1
        elif hf[j] in _HF_NAMESPACES:
            j -= 1
        elif ours[i] in _OUR_WRAPPERS and all(c in _HF_NAMESPACES for c in hf[: j + 1]):
            i -= 1
        else:
            return None
    if any(c not in _HF_NAMESPACES for c in hf[: j + 1]):
        return None
    if any(c not in _OUR_WRAPPERS for c in ours[: i + 1]):
        return None
    if not any(c.isdigit() for c in ours):
        # A model-global module (lm_head, embeddings) is not adapted yet.
        return None
    return matched


def _resolve_experts(hf_module: str, moe_layers: dict[str, MoELayer]) -> str:
    """The MoE layer a PEFT fused-expert module path adapts.

    PEFT nests one wrapper per target parameter (``experts`` and
    ``experts.base_layer``); either names the layer's experts.
    """
    path = hf_module
    while path.endswith(".base_layer"):
        path = path[: -len(".base_layer")]
    parent, _, leaf = path.rpartition(".")
    scored = []
    for name in moe_layers:
        our_parent, _, our_leaf = name.rpartition(".")
        if our_leaf != leaf:
            continue
        score = _align(our_parent.split("."), parent.split("."))
        if score is not None:
            scored.append((score, name))
    if not scored:
        raise ValueError(f"LoRA experts {hf_module!r} match no MoE layer")
    top = max(score for score, _ in scored)
    best = [name for score, name in scored if score == top]
    if len(best) != 1:
        raise ValueError(f"LoRA experts {hf_module!r} are ambiguous: {best}")
    return best[0]


# The routed-MoE solutions whose route stages take LoRA deltas.
_LORA_MOE_KERNELS = frozenset(
    {"triton_bf16_precomputed_moe_apply", "triton_fp8_block_precomputed_moe_apply"}
)


def _expert_projection(hf_module: str, weights, lora: LoraExperts) -> str:
    """Whether fused-expert weights adapt gate/up or down, by their shapes."""
    num_experts, _, in_features = weights.a.shape
    out_features = weights.b.shape[1]
    if num_experts != lora.num_experts:
        raise ValueError(
            f"LoRA experts {hf_module!r} cover {num_experts} experts, the layer "
            f"has {lora.num_experts} (expert parallelism is not supported)"
        )
    # Adapters cover the full intermediate size; each rank keeps its partition.
    hidden, inter = lora.hidden_size, lora.intermediate_size * lora.tp_size
    gate_up = (
        in_features == hidden and out_features % 2 == 0 and out_features // 2 <= inter
    )
    down = out_features == hidden and in_features <= inter
    if gate_up == down:
        raise ValueError(
            f"LoRA experts {hf_module!r} with A {tuple(weights.a.shape)} and "
            f"B {tuple(weights.b.shape)} fit neither or both expert projections"
        )
    return "gate_up" if gate_up else "down"


def _replicated_slices(
    module: ReplicatedLinear, stacked_params: Sequence[tuple[str, str, ShardId]]
) -> int:
    """How many equal sub-projections a fused replicated linear packs.

    A replicated linear does not record its packing; the stacked table does
    (``gate_up_proj`` <- ``gate_proj`` 0, ``up_proj`` 1).
    """
    leaf = module.prefix.rpartition(".")[2]
    shards = [shard for fused, _, shard in stacked_params if fused.strip(".") == leaf]
    if any(isinstance(shard, str) for shard in shards):
        raise NotImplementedError(
            f"LoRA on {module.prefix}: a replicated QKV linear has unequal slices"
        )
    indices = {i for shard in shards for i in _slice_indices(shard)}
    return max(indices) + 1 if indices else 1


def _slice_layout(
    module: LinearBase, stacked_params: Sequence[tuple[str, str, ShardId]]
) -> tuple[tuple[int, ...], int]:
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
        return _full_slice_sizes(module, stacked_params), module.input_size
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


def _full_slice_sizes(
    module: LinearBase, stacked_params: Sequence[tuple[str, str, ShardId]]
) -> tuple[int, ...]:
    """The unsharded output width of each sub-projection."""
    if isinstance(module, QKVParallelLinear):
        return (
            module.total_num_heads * module.head_size,
            module.total_num_kv_heads * module.head_size,
            module.total_num_kv_heads * module.head_size,
        )
    if isinstance(module, ColumnParallelLinear):
        return tuple(module.output_sizes)
    if isinstance(module, ReplicatedLinear):
        slices = _replicated_slices(module, stacked_params)
        if module.output_size % slices:
            raise ValueError(
                f"LoRA on {module.prefix}: {module.output_size} rows do not split "
                f"into {slices} equal sub-projections"
            )
        return (module.output_size // slices,) * slices
    return (module.output_size,)


class LoraManager:
    """GPU-resident LoRA adapters of one model and their per-step segments.

    Every base linear an adapter targets gets a :class:`LoraLinear`; the
    linear adds the delta inside its own forward, so no model code changes.
    Adapter ids are 1-based in load order; 0 selects the base model.

    Args:
        model: The loaded target model.
        module_path: Maps an adapter's module path onto the model's naming
            (``BaseCausalLM.lora_module_path``).
        adapters: Adapters to make resident, one GPU slot each.
        num_slots: GPU slots; at least ``len(adapters)``.
        max_rank: Largest rank a slot holds; at least every adapter's rank.
        max_num_tokens: Most rows one forward carries.
        stacked_params: The model's ``(fused, HF name, shard id)`` table.
        device: Model device.
    """

    def __init__(
        self,
        *,
        model: nn.Module,
        module_path: Callable[[str], str],
        adapters: Sequence[LoraAdapter],
        num_slots: int,
        max_rank: int,
        max_num_tokens: int,
        stacked_params: Sequence[tuple[str, str, ShardId]],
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
        self.max_num_tokens = max_num_tokens
        self.device = device
        self.adapter_ids: dict[str, int] = {
            adapter.name: i + 1 for i, adapter in enumerate(adapters)
        }
        # Adapter id -> slot; every loaded adapter stays resident.
        self._slot_of_id: dict[int, int] = {i + 1: i for i in range(len(adapters))}

        # seg_lens | seg_indptr | row slots | row permutation in one buffer:
        # one H2D copy per forward. Segment s holds the rows of slot s (the
        # kernels' sorted-by-adapter layout), so the launch grid depends only
        # on the slot count and the forward's row count, never on its
        # requests. Row slots (-1 = base model) cover the whole capacity, so
        # a padded graph row never keeps an earlier step's adapter; routed
        # expert LoRA reads them per token.
        self._rows_at = 2 * num_slots + 1
        self._perm_at = self._rows_at + max_num_tokens
        self._meta = torch.zeros(
            self._perm_at + max_num_tokens, dtype=torch.int32, device=device
        )
        self._meta[self._rows_at : self._perm_at].fill_(NO_LORA_SLOT)
        self._all_base = True
        # Pinned staging for that copy, reused round-robin. A slot is
        # rewritten only after the event of its last copy completes: with
        # overlap scheduling the CPU prepares step N+1 while step N's copy may
        # still be queued, and a fresh pinned allocation per step was observed
        # to be reused before its copy ran (a later request's prefill then
        # read another step's segments).
        self._staging = [
            torch.empty(self._meta.numel(), dtype=torch.int32, pin_memory=True)
            for _ in range(_STAGING_SLOTS)
        ]
        self._staging_done: list[torch.Event | None] = [None] * _STAGING_SLOTS
        self._staging_next = 0
        self.segments = LoraSegments(
            bs=num_slots,
            max_len=0,
            seg_lens=self._meta[:num_slots],
            seg_indptr=self._meta[num_slots : 2 * num_slots + 1],
            weight_indices=torch.arange(num_slots, dtype=torch.int32, device=device),
            permutation=self._meta[self._perm_at :],
            lora_ranks=torch.tensor(
                [a.rank for a in adapters] + [0] * (num_slots - len(adapters)),
                dtype=torch.int32,
                device=device,
            ),
            scalings=torch.ones(num_slots, dtype=torch.float32, device=device),
            row_slots=self._meta[self._rows_at : self._perm_at],
        )

        linears = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, LinearBase)
        }
        # Plain nn.Linear layers of eager encoder towers the model declares.
        encoder_linears: dict[str, nn.Linear] = {}
        if isinstance(model, EncoderLoraHost):
            encoder_linears = {
                name: module
                for name, module in model.named_modules()
                if isinstance(module, nn.Linear)
                and name.startswith(model.lora_encoder_prefixes)
            }
        candidates = {**linears, **encoder_linears}
        all_targets = [
            {
                hf: self._resolve(module_path(hf), candidates, stacked_params)
                for hf in adapter.modules
            }
            for adapter in adapters
        ]
        for targets in all_targets:
            for hf, target in targets.items():
                module = candidates[target.module_name]
                bypassed = (
                    module.lora_bypassed_by if isinstance(module, LinearBase) else None
                )
                if bypassed is not None:
                    raise NotImplementedError(
                        f"LoRA module {hf!r} adapts {target.module_name}, whose "
                        f"forward does not run: {bypassed}"
                    )
        resolved = [
            {hf: t for hf, t in r.items() if t.module_name in linears}
            for r in all_targets
        ]
        encoder_targets = [
            {hf: t for hf, t in r.items() if t.module_name in encoder_linears}
            for r in all_targets
        ]
        self.linears: dict[str, LoraLinear] = {}
        for name in sorted({t.module_name for r in resolved for t in r.values()}):
            module = linears[name]
            if module.lora is not None:
                raise RuntimeError(f"{name} already has LoRA weights attached")
            slice_sizes, input_size = _slice_layout(module, stacked_params)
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
            self._write_adapter(slot, adapter, targets, linears, stacked_params)

        self.encoder: EncoderLora | None = None
        encoder_names = sorted(
            {t.module_name for r in encoder_targets for t in r.values()}
        )
        if encoder_names:
            self.encoder = EncoderLora(self._slot_of_id)
            for name in encoder_names:
                self.encoder.linears[name] = EncoderLoraLinear(
                    owner=self.encoder,
                    linear=encoder_linears[name],
                    max_rank=max_rank,
                    num_slots=num_slots,
                )
            for slot, (adapter, targets) in enumerate(
                zip(adapters, encoder_targets, strict=True)
            ):
                per_module = {}
                for hf_module, target in targets.items():
                    linear = encoder_linears[target.module_name]
                    weights = adapter.modules[hf_module]
                    if tuple(weights.a.shape)[1:] != (linear.in_features,) or (
                        weights.b.shape[0] != linear.out_features
                    ):
                        raise ValueError(
                            f"LoRA {adapter.name}: {hf_module} A {tuple(weights.a.shape)} "
                            f"/ B {tuple(weights.b.shape)} do not fit "
                            f"{target.module_name} ({linear.in_features} -> "
                            f"{linear.out_features})"
                        )
                    if target.module_name in per_module:
                        raise ValueError(
                            f"LoRA {adapter.name}: two modules map to {target.module_name}"
                        )
                    per_module[target.module_name] = weights
                for name, lora in self.encoder.linears.items():
                    weights = per_module.get(name)
                    lora.write_slot(
                        slot,
                        (
                            None
                            if weights is None
                            else (
                                weights.a.to(lora.a.dtype),
                                weights.b.to(lora.b.dtype),
                            )
                        ),
                    )
            model.encoder_lora = self.encoder

        # Modules that drop rows mid-forward narrow the segments there.
        for module in model.modules():
            if isinstance(module, LoraRowsHost):
                module.lora_segments = self.segments

        moe_layers = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, MoELayer)
        }
        expert_targets = [
            {
                hf: _resolve_experts(module_path(hf), moe_layers)
                for hf in adapter.experts
            }
            for adapter in adapters
        ]
        self.experts: dict[str, LoraExperts] = {}
        for name in sorted({t for r in expert_targets for t in r.values()}):
            layer = moe_layers[name]
            if layer.lora is not None:
                raise RuntimeError(f"{name} already has LoRA weights attached")
            if layer.plan["apply_kernel_name"] not in _LORA_MOE_KERNELS:
                raise NotImplementedError(
                    f"LoRA on the experts of {name} runs on the Triton BF16 or "
                    f"block-FP8 experts (--moe-backend triton), not "
                    f"{layer.plan['apply_kernel_name']}"
                )
            if layer.ep_size != 1:
                raise NotImplementedError(
                    f"LoRA on the experts of {name} with expert parallelism"
                )
            w2 = layer.w2_weight
            lora = LoraExperts(
                row_slots=self.row_slots,
                num_slots=num_slots,
                num_experts=w2.shape[0],
                hidden_size=w2.shape[1],
                intermediate_size=w2.shape[2],
                tp_rank=layer.tp_rank,
                tp_size=layer.tp_size,
                max_rank=max_rank,
                # FP8 experts take BF16 activations (the kernel's signature).
                dtype=w2.dtype if w2.dtype.itemsize >= 2 else torch.bfloat16,
                device=device,
            )
            layer.lora = lora
            self.experts[name] = lora
        for slot, (adapter, targets) in enumerate(
            zip(adapters, expert_targets, strict=True)
        ):
            per_layer: dict[str, dict[str, tuple]] = {}
            for hf_module, name in targets.items():
                lora = self.experts[name]
                weights = adapter.experts[hf_module]
                kind = _expert_projection(hf_module, weights, lora)
                if kind in per_layer.setdefault(name, {}):
                    raise ValueError(
                        f"LoRA {adapter.name}: two modules adapt the {kind} "
                        f"projection of {name}"
                    )
                per_layer[name][kind] = (
                    weights.a.to(lora.routed.gate_up_a.dtype),
                    weights.b.to(lora.routed.gate_up_a.dtype),
                )
            for name, lora in self.experts.items():
                projections = per_layer.get(name, {})
                lora.write_slot(
                    slot, projections.get("gate_up"), projections.get("down")
                )

    @staticmethod
    def _resolve(
        hf_module: str,
        linears: dict[str, nn.Module],
        stacked_params: Sequence[tuple[str, str, ShardId]],
    ) -> _Target:
        """Find the base linear (and slices) a PEFT module path adapts.

        The leaf is mapped through the stacked table (``q_proj`` ->
        ``qkv_proj`` slice 0); the parent path is aligned with our module
        names from the end (:func:`_align`), which absorbs the namespaces
        loaders remap (``model.language_model.``, a ``self_attn`` our layer
        does not have). The best alignment must be unique.
        """
        parent, _, leaf = hf_module.rpartition(".")
        candidates: list[tuple[str, tuple[int, ...]]] = [(leaf, (0,))]
        for fused, hf_name, shard in stacked_params:
            # Tables may write names dotted (".q_proj.") to anchor a match.
            if leaf == hf_name.strip("."):
                candidates.insert(0, (fused.strip("."), _slice_indices(shard)))
        hf_parts = parent.split(".")
        scored: list[tuple[int, str, tuple[int, ...]]] = []
        for leaf_name, indices in candidates:
            for name in linears:
                our_parent, _, our_leaf = name.rpartition(".")
                if our_leaf != leaf_name:
                    continue
                score = _align(our_parent.split("."), hf_parts)
                if score is not None:
                    scored.append((score, name, indices))
        if not scored:
            raise ValueError(f"LoRA module {hf_module!r} matches no linear layer")
        top = max(score for score, _, _ in scored)
        best = {(name, indices) for score, name, indices in scored if score == top}
        if len(best) != 1:
            raise ValueError(
                f"LoRA module {hf_module!r} is ambiguous: {sorted(n for n, _ in best)}"
            )
        ((name, indices),) = best
        return _Target(module_name=name, slice_indices=indices)

    def _write_adapter(
        self,
        slot: int,
        adapter: LoraAdapter,
        targets: dict[str, _Target],
        linears: dict[str, LinearBase],
        stacked_params: Sequence[tuple[str, str, ShardId]],
    ) -> None:
        per_module: dict[str, list] = {}
        for hf_module, target in targets.items():
            module = linears[target.module_name]
            full = _full_slice_sizes(module, stacked_params)
            weights = adapter.modules[hf_module]
            if weights.a.shape[1] != module.input_size:
                raise ValueError(
                    f"LoRA {adapter.name}: {hf_module} A has input width "
                    f"{weights.a.shape[1]}, {target.module_name} has {module.input_size}"
                )
            widths = [full[i] for i in target.slice_indices]
            if weights.b.shape[0] != sum(widths):
                raise ValueError(
                    f"LoRA {adapter.name}: {hf_module} B has output width "
                    f"{weights.b.shape[0]}, {target.module_name} slices "
                    f"{target.slice_indices} have {sum(widths)}"
                )
            slices = per_module.setdefault(target.module_name, [None] * len(full))
            # A module spanning several slices shares its A across them.
            for index, b in zip(
                target.slice_indices, weights.b.split(widths), strict=True
            ):
                if slices[index] is not None:
                    raise ValueError(
                        f"LoRA {adapter.name}: two modules map to "
                        f"{target.module_name} slice {index}"
                    )
                slices[index] = _shard(module, index, weights.a, b)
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
        """Refill the segment metadata for one forward.

        Args:
            lora_ids: Each request's adapter id, 0 for the base model, in
                forward row order.
            input_lengths: Each request's row count in this forward.
        """
        if len(lora_ids) != len(input_lengths):
            raise ValueError(
                f"{len(lora_ids)} adapter ids for {len(input_lengths)} requests"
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
            # Every segment is already empty.
            return
        lengths = np.asarray(input_lengths, dtype=np.int64)
        num_rows = int(lengths.sum())
        if num_rows > self.max_num_tokens:
            raise ValueError(
                f"{num_rows} rows exceed the LoRA row capacity {self.max_num_tokens}"
            )
        # Base rows sort last, past every slot's segment.
        row_slots = np.repeat(
            np.where(np.asarray(slots) == NO_LORA_SLOT, self.num_slots, slots),
            lengths,
        )
        counts = np.bincount(row_slots, minlength=self.num_slots + 1)[: self.num_slots]
        n = self.num_slots
        size = self._perm_at + num_rows
        slot = self._staging_next
        self._staging_next = (slot + 1) % _STAGING_SLOTS
        done = self._staging_done[slot]
        if done is not None:
            done.synchronize()
        host = self._staging[slot][:size]
        meta = host.numpy()
        meta[:n] = counts
        meta[n] = 0
        meta[n + 1 : 2 * n + 1] = np.cumsum(counts)
        rows = meta[self._rows_at : self._perm_at]
        rows[:num_rows] = np.where(row_slots == n, NO_LORA_SLOT, row_slots)
        rows[num_rows:] = NO_LORA_SLOT
        meta[self._perm_at :] = np.argsort(row_slots, kind="stable")
        self._meta[:size].copy_(host, non_blocking=True)
        if done is None:
            done = self._staging_done[slot] = torch.Event(device=self.device)
        done.record()
        self._all_base = all_base

    def clear(self) -> None:
        """Empty every segment (before dummy or captured forwards)."""
        self._meta.zero_()
        self._meta[self._rows_at : self._perm_at].fill_(NO_LORA_SLOT)
        self._all_base = True

    @property
    def row_slots(self) -> torch.Tensor:
        """``(max_num_tokens,)`` int32 adapter slot of each row, -1 for base."""
        return self._meta[self._rows_at : self._perm_at]


def load_lora_manager(
    *,
    model: nn.Module,
    module_path: Callable[[str], str],
    lora_modules: Sequence[tuple[str, str]],
    max_loras: int | None,
    max_lora_rank: int | None,
    max_num_tokens: int,
    stacked_params: Sequence[tuple[str, str, ShardId]],
    device: torch.device,
) -> LoraManager:
    """Load ``(name, path)`` PEFT adapters onto ``model``.

    Args:
        model: The loaded target model.
        module_path: Maps an adapter's module path onto the model's naming.
        lora_modules: Adapters in id order (id 1 first).
        max_loras: GPU slots; None for one per adapter.
        max_lora_rank: Largest slot rank; None for the largest adapter rank.
        max_num_tokens: Most rows one forward carries.
        stacked_params: The model's fused-projection table; empty for
            :data:`DEFAULT_STACKED_PARAMS`.
        device: Model device.
    """
    adapters = [load_peft_adapter(name, path) for name, path in lora_modules]
    manager = LoraManager(
        model=model,
        module_path=module_path,
        adapters=adapters,
        num_slots=len(adapters) if max_loras is None else max_loras,
        max_rank=(
            max(a.rank for a in adapters) if max_lora_rank is None else max_lora_rank
        ),
        max_num_tokens=max_num_tokens,
        stacked_params=stacked_params or DEFAULT_STACKED_PARAMS,
        device=device,
    )
    for adapter in adapters:
        logger.info(
            f"LoRA adapter {adapter.name!r} (id {manager.adapter_id(adapter.name)}, "
            f"rank {adapter.rank}) from {adapter.path}: {len(adapter.modules)} modules"
        )
    num_encoder = 0 if manager.encoder is None else len(manager.encoder.linears)
    logger.info(
        f"LoRA deltas attached to {len(manager.linears)} linear layers, "
        f"{len(manager.experts)} MoE expert layers and {num_encoder} encoder linears"
    )
    return manager
