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

"""Read a PEFT LoRA adapter directory into per-module (A, B) pairs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tokenspeed.runtime.utils.server_args import ServerArgs

_PEFT_PREFIX = "base_model.model."
_KEY = re.compile(r"(?P<module>.+)\.lora_(?P<ab>A|B)\.weight")


@dataclass(frozen=True)
class LoraModuleWeights:
    """One adapted module, as PEFT applies it: ``y += B @ (A @ x)``.

    ``b`` already carries the module's scaling (``alpha / r``, or
    ``alpha / sqrt(r)`` with rsLoRA), so every slot runs with scaling 1.
    """

    a: torch.Tensor  # (rank, in_features), float32, CPU
    b: torch.Tensor  # (out_features, rank), float32, CPU


@dataclass(frozen=True)
class LoraExpertWeights:
    """LoRA on a fused expert parameter (PEFT ``target_parameters``).

    Expert ``e`` adds ``b[e] @ (a[e] @ x)``; scaling is folded into ``b``.
    """

    a: torch.Tensor  # (num_experts, rank, in_features), float32, CPU
    b: torch.Tensor  # (num_experts, out_features, rank), float32, CPU


@dataclass(frozen=True)
class LoraAdapter:
    """A PEFT adapter keyed by the Hugging Face module path it adapts.

    ``rank`` is the largest module rank; smaller-rank modules are
    zero-padded to it when written into a slot.
    """

    name: str
    path: str
    rank: int
    base_model: str | None
    modules: dict[str, LoraModuleWeights]
    # Fused-expert parameters, keyed by the PEFT module path that wraps them
    # (``...mlp.experts`` / ``...mlp.experts.base_layer``).
    experts: dict[str, LoraExpertWeights]


def _pattern_value(patterns: dict, module: str, default):
    """PEFT's ``rank_pattern`` / ``alpha_pattern`` lookup for one module."""
    for key, value in patterns.items():
        if key == module or re.fullmatch(rf"(.*\.)?{key}", module):
            return value
    return default


def _expert_parameter(module: str, target_parameters: list[str]) -> str | None:
    """The fused-expert parameter a PEFT ``ParamWrapper`` module path adapts.

    PEFT wraps a module's target parameters in ``target_parameters`` order,
    each wrapper around the previous one: ``experts.base_layer`` adapts the
    first parameter, ``experts`` the last. An entry names the parameter by its
    full module path or a suffix of it (``mlp.experts.down_proj``).

    Returns:
        ``<module path>.<parameter>``, or None when no entry names the module.
    """
    base, depth = module, 0
    while base.endswith(".base_layer"):
        base, depth = base[: -len(".base_layer")], depth + 1
    params: list[str] = []
    for entry in target_parameters:
        owner, _, param = entry.rpartition(".")
        if (owner == base or base.endswith(f".{owner}")) and param not in params:
            params.append(param)
    if depth >= len(params):
        return None
    return f"{base}.{params[len(params) - 1 - depth]}"


def adapter_prefix_namespace(path: str) -> str:
    """The prefix-cache namespace of a PEFT adapter directory.

    A digest of its config and weight files, so cached KV is shared only by
    requests on byte-identical adapters, also across restarts (the L3 store)
    and when a name is pointed at another adapter.
    """
    digest = hashlib.sha256()
    for name in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "adapter_model.bin",
    ):
        file_path = os.path.join(path, name)
        if not os.path.exists(file_path):
            continue
        digest.update(name.encode())
        with open(file_path, "rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    return f"lora:{digest.hexdigest()}"


def lora_prefix_namespaces(server_args: ServerArgs) -> tuple[str, ...]:
    """Each served adapter's prefix-cache namespace, in ``--lora-modules`` order.

    Adapter id ``i + 1`` hashes its prompts under entry ``i``. Without prefix
    caching nothing is matched, so every entry is empty and no file is hashed.
    """
    if not server_args.enable_lora:
        return ()
    paths = [path for _, path in server_args.lora_module_paths()]
    if not server_args.enable_prefix_caching:
        return ("",) * len(paths)
    return tuple(adapter_prefix_namespace(path) for path in paths)


def _load_tensors(path: str) -> dict[str, torch.Tensor]:
    st = os.path.join(path, "adapter_model.safetensors")
    if os.path.exists(st):
        from safetensors.torch import load_file

        return load_file(st, device="cpu")
    bin_path = os.path.join(path, "adapter_model.bin")
    if os.path.exists(bin_path):
        return torch.load(bin_path, map_location="cpu", weights_only=True)
    raise FileNotFoundError(
        f"LoRA adapter {path!r} has neither adapter_model.safetensors nor "
        "adapter_model.bin"
    )


def load_peft_adapter(name: str, path: str) -> LoraAdapter:
    """Load a PEFT LoRA adapter directory.

    Args:
        name: The name requests select the adapter by.
        path: Directory holding ``adapter_config.json`` and the weights.

    Returns:
        The adapter with scaling folded into each module's B.

    Raises:
        ValueError: For PEFT features the runtime does not apply (DoRA,
            trained biases, ``modules_to_save``, embedding LoRA), so an
            adapter is never served with part of it silently dropped.
    """
    config_path = os.path.join(path, "adapter_config.json")
    with open(config_path) as f:
        config = json.load(f)
    if config.get("peft_type", "LORA") != "LORA":
        raise ValueError(f"{path}: peft_type {config['peft_type']!r} is not LoRA")
    if config.get("use_dora"):
        raise ValueError(f"{path}: DoRA adapters are not supported")
    if config.get("bias", "none") != "none":
        raise ValueError(f"{path}: adapters with trained biases are not supported")
    if config.get("modules_to_save"):
        raise ValueError(
            f"{path}: modules_to_save {config['modules_to_save']} replaces whole "
            "modules, which is not supported"
        )
    default_rank = int(config["r"])
    default_alpha = float(config.get("lora_alpha", default_rank))
    rank_pattern = config.get("rank_pattern") or {}
    alpha_pattern = config.get("alpha_pattern") or {}
    use_rslora = bool(config.get("use_rslora", False))

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in _load_tensors(path).items():
        if not key.startswith(_PEFT_PREFIX):
            raise ValueError(f"{path}: unexpected tensor {key!r}")
        match = _KEY.fullmatch(key[len(_PEFT_PREFIX) :])
        if match is None:
            raise ValueError(
                f"{path}: tensor {key!r} is not a lora_A / lora_B weight "
                "(embedding LoRA and DoRA magnitudes are not supported)"
            )
        pairs.setdefault(match["module"], {})[match["ab"]] = tensor

    target_parameters = list(config.get("target_parameters") or [])
    modules: dict[str, LoraModuleWeights] = {}
    experts: dict[str, LoraExpertWeights] = {}
    for module, ab in sorted(pairs.items()):
        if set(ab) != {"A", "B"}:
            raise ValueError(
                f"{path}: {module} lacks lora_{({'A', 'B'} - set(ab)).pop()}"
            )
        a, b = ab["A"].float(), ab["B"].float()
        param = _expert_parameter(module, target_parameters)
        if param is not None:
            # Patterns name the parameter (``mlp.experts.down_proj``).
            experts[module] = _expert_weights(
                path,
                module,
                a,
                b,
                rank=int(_pattern_value(rank_pattern, param, default_rank)),
                alpha=float(_pattern_value(alpha_pattern, param, default_alpha)),
                use_rslora=use_rslora,
            )
            continue
        rank = int(_pattern_value(rank_pattern, module, default_rank))
        if a.dim() != 2 or b.dim() != 2 or a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(
                f"{path}: {module} has A {tuple(a.shape)} and B {tuple(b.shape)}, "
                f"expected rank {rank}"
            )
        alpha = float(_pattern_value(alpha_pattern, module, default_alpha))
        scaling = alpha / math.sqrt(rank) if use_rslora else alpha / rank
        modules[module] = LoraModuleWeights(
            a=a.contiguous(), b=(b * scaling).contiguous()
        )
    if not modules and not experts:
        raise ValueError(f"{path}: adapter has no LoRA weights")
    return LoraAdapter(
        name=name,
        path=path,
        rank=max(
            [m.a.shape[0] for m in modules.values()]
            + [m.a.shape[1] for m in experts.values()]
        ),
        base_model=config.get("base_model_name_or_path"),
        modules=modules,
        experts=experts,
    )


def _expert_weights(
    path: str,
    module: str,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    rank: int,
    alpha: float,
    use_rslora: bool,
) -> LoraExpertWeights:
    """Split PEFT's fused-expert A / B into per-expert pairs.

    PEFT's ``ParamWrapper`` (peft >= 0.19) stores A as ``(experts * r, in)``,
    expert-major, and B as ``(out, r * experts)``, rank-major.
    """
    num_experts, extra = divmod(a.shape[0], rank)
    if extra or b.dim() != 2 or b.shape[1] != a.shape[0]:
        raise ValueError(
            f"{path}: {module} has A {tuple(a.shape)} and B {tuple(b.shape)}, "
            f"not a rank-{rank} fused-expert LoRA"
        )
    scaling = alpha / math.sqrt(rank) if use_rslora else alpha / rank
    per_expert_a = a.reshape(num_experts, rank, a.shape[1])
    per_expert_b = b.reshape(b.shape[0], rank, num_experts).permute(2, 0, 1)
    return LoraExpertWeights(
        a=per_expert_a.contiguous(), b=(per_expert_b * scaling).contiguous()
    )
