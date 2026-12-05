# Copyright (c) 2026 LightSeek Foundation
# Copyright (c) 2026 UnieAI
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

"""Serve-time LoRA for the diffusion pipelines (MiniMax-H3, H3-Image, Music3).

Each ``--lora COMPONENT=PATH`` adapter is fused into the ``nn.Linear`` weights
of one pipeline component (``transformer``, ``transformer_ref``,
``language_model``) right after ``load_components``:
``W += scale * alpha / rank * B @ A``. Fusing happens before anything copies
or wraps those weights (the H3 AdaLN memo and context parallel, the Music3
AR engine's fused projections), so every residency layout serves the adapter
at the base model's per-step cost. The adapter is fixed for the server's
lifetime; there is no per-request selection.

Key formats:

* ``minimax_h3``: H3 and H3-Image DiT adapters (ai-toolkit / ComfyUI / kohya /
  musubi / DiffSynth / diffusers). Diffusers' ``MiniMaxH3LoraLoaderMixin``
  maps them onto the Diffusers DiT names (fused QKV split, ``fc1`` halves
  swapped, ``.alpha`` folded) and reads a ``__metadata__`` alpha. The H3-Image
  DiT uses the same module names as the H3 one.
* ``peft``: ``<prefix><module>.lora_A.weight`` / ``.lora_B.weight`` keys whose
  module path is relative to the component after an optional
  ``base_model.model.`` and ``<COMPONENT>.`` prefix (Music3 SimpleTuner LM
  adapters, diffusers-saved Qwen-Image LoRAs). The alpha comes from the
  file's diffusers ``lora_adapter_metadata`` (``<COMPONENT>.lora_alpha``);
  without it ``alpha == rank``.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import torch
from torch import nn

from tokenspeed.runtime.utils import get_colorful_logger

logger = get_colorful_logger(__name__)

__all__ = [
    "DiffusionLora",
    "LORA_KEY_FORMATS",
    "add_lora_arguments",
    "apply_loras",
    "fuse_lora",
    "load_lora_factors",
    "parse_lora_args",
]

LORA_KEY_FORMATS = ("minimax_h3", "peft")

_A_SUFFIX = ".lora_A.weight"
_B_SUFFIX = ".lora_B.weight"


@dataclass(frozen=True)
class DiffusionLora:
    """One adapter fused at load.

    ``component`` names the pipeline component it edits; ``scale`` is the
    strength (1.0 is the strength the adapter was trained at).
    """

    component: str
    path: str
    scale: float


def add_lora_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare ``--lora`` / ``--lora-scale`` on a diffusion entrypoint parser."""
    parser.add_argument(
        "--lora",
        action="append",
        default=None,
        metavar="COMPONENT=PATH",
        help=(
            "Fuse a LoRA .safetensors file into a pipeline component at load "
            "(repeatable; e.g. transformer=/path/lora.safetensors)."
        ),
    )
    parser.add_argument(
        "--lora-scale",
        action="append",
        type=float,
        default=None,
        metavar="SCALE",
        help="Strength per --lora, in the same order (default 1.0 for all).",
    )


def parse_lora_args(
    entries: list[str] | None, scales: list[float] | None
) -> tuple[DiffusionLora, ...]:
    """Turn ``--lora`` / ``--lora-scale`` values into ``DiffusionLora`` specs."""
    entries = entries or []
    if scales is not None and len(scales) != len(entries):
        raise ValueError(
            f"--lora-scale given {len(scales)} time(s) for {len(entries)} --lora "
            "adapter(s); pass one scale per adapter or none"
        )
    loras = []
    for index, entry in enumerate(entries):
        component, sep, path = entry.partition("=")
        if not sep or not component or not path:
            raise ValueError(f"--lora {entry!r} must look like COMPONENT=PATH")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"--lora {entry!r}: {path} is not a file")
        scale = 1.0 if scales is None else float(scales[index])
        loras.append(DiffusionLora(component=component, path=path, scale=scale))
    return tuple(loras)


def _pair_factors(
    state_dict: dict[str, torch.Tensor], *, path: str
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Group ``<module>.lora_A/B.weight`` keys into ``{module: (A, B)}``."""
    factors = {}
    for key in state_dict:
        if key.endswith(_A_SUFFIX):
            module = key[: -len(_A_SUFFIX)]
            b_key = module + _B_SUFFIX
            if b_key not in state_dict:
                raise ValueError(f"{path}: {key} has no matching {b_key}")
            factors[module] = (state_dict[key], state_dict[b_key])
        elif not key.endswith(_B_SUFFIX):
            raise ValueError(f"{path}: unsupported LoRA tensor {key}")
        elif key[: -len(_B_SUFFIX)] + _A_SUFFIX not in state_dict:
            raise ValueError(f"{path}: {key} has no matching lora_A")
    if not factors:
        raise ValueError(f"{path}: no lora_A/lora_B tensors")
    return factors


def _strip_prefix(keys: dict[str, torch.Tensor], prefix: str) -> dict:
    return {
        (key[len(prefix) :] if key.startswith(prefix) else key): value
        for key, value in keys.items()
    }


def load_lora_factors(
    lora: DiffusionLora, *, key_format: str
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float | None]:
    """Read an adapter file as ``({module: (A, B)}, network_alpha)``.

    Module paths are relative to ``lora.component``. ``network_alpha`` is
    ``None`` when the file defines none (scale ``alpha / rank`` is then 1, or
    already folded into the factors).
    """
    if key_format == "minimax_h3":
        from diffusers.loaders import MiniMaxH3LoraLoaderMixin

        state_dict, metadata = MiniMaxH3LoraLoaderMixin.lora_state_dict(
            lora.path, return_lora_metadata=True
        )
        # Converted keys carry the partition they were trained against
        # (``transformer.`` for every published H3 LoRA); the adapter is fused
        # into the component named on the command line.
        prefixes = {key.split(".", 1)[0] for key in state_dict}
        if len(prefixes) != 1:
            raise ValueError(
                f"{lora.path}: LoRA spans several DiT partitions {sorted(prefixes)}; "
                "pass one --lora per partition file"
            )
        (prefix,) = prefixes
        state_dict = _strip_prefix(state_dict, f"{prefix}.")
        network_alpha = None
        if metadata:
            if metadata.get(f"{prefix}.alpha_pattern") or metadata.get(
                f"{prefix}.rank_pattern"
            ):
                raise NotImplementedError(
                    f"{lora.path}: per-module alpha/rank patterns are not supported"
                )
            if f"{prefix}.lora_alpha" in metadata:
                network_alpha = float(metadata[f"{prefix}.lora_alpha"])
    elif key_format == "peft":
        from safetensors import safe_open
        from safetensors.torch import load_file

        state_dict = _strip_prefix(load_file(lora.path), "base_model.model.")
        state_dict = _strip_prefix(state_dict, f"{lora.component}.")
        with safe_open(lora.path, "pt") as handle:
            raw = (handle.metadata() or {}).get("lora_adapter_metadata")
        network_alpha = _metadata_alpha(json.loads(raw), lora) if raw else None
    else:
        raise ValueError(
            f"key_format={key_format!r} must be one of {list(LORA_KEY_FORMATS)}"
        )
    return _pair_factors(state_dict, path=lora.path), network_alpha


def _metadata_alpha(metadata: dict, lora: DiffusionLora) -> float | None:
    """The network alpha a diffusers ``lora_adapter_metadata`` records."""
    prefix = f"{lora.component}."
    for flag in ("use_dora", "use_rslora"):
        if metadata.get(prefix + flag):
            raise NotImplementedError(f"{lora.path}: {flag} adapters are not supported")
    for pattern in ("rank_pattern", "alpha_pattern"):
        if metadata.get(prefix + pattern):
            raise NotImplementedError(
                f"{lora.path}: per-module {pattern} is not supported"
            )
    alpha = metadata.get(prefix + "lora_alpha")
    return None if alpha is None else float(alpha)


@torch.no_grad()
def fuse_lora(
    component: nn.Module,
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    scale: float,
    network_alpha: float | None,
) -> int:
    """Add ``scale * alpha / rank * B @ A`` to each targeted ``nn.Linear``.

    Every module path must name an ``nn.Linear`` of ``component`` with matching
    shapes; nothing is fused unless all of them do. Returns the module count.
    """
    modules = dict(component.named_modules())
    targets = []
    for path, (lora_a, lora_b) in factors.items():
        linear = modules.get(path)
        if not isinstance(linear, nn.Linear):
            raise ValueError(
                f"LoRA module {path!r} is not an nn.Linear of "
                f"{type(component).__name__}"
            )
        rank = lora_a.shape[0]
        if tuple(lora_a.shape) != (rank, linear.in_features) or tuple(lora_b.shape) != (
            linear.out_features,
            rank,
        ):
            raise ValueError(
                f"LoRA {path!r}: A {tuple(lora_a.shape)} / B {tuple(lora_b.shape)} "
                f"do not fit Linear({linear.in_features}, {linear.out_features})"
            )
        if not linear.weight.dtype.is_floating_point:
            raise ValueError(
                f"LoRA {path!r}: cannot fuse into {linear.weight.dtype} weights"
            )
        targets.append((linear, lora_a, lora_b, rank))
    for linear, lora_a, lora_b, rank in targets:
        weight = linear.weight
        factor = scale * (1.0 if network_alpha is None else network_alpha / rank)
        # Accumulate in fp32 and round once, as PEFT's merge does.
        delta = lora_b.to(weight.device, torch.float32) @ lora_a.to(
            weight.device, torch.float32
        )
        weight.copy_((weight.float() + factor * delta).to(weight.dtype))
    return len(targets)


def apply_loras(
    pipes: list, loras: tuple[DiffusionLora, ...], *, key_format: str
) -> None:
    """Fuse every adapter into the pipeline (of ``pipes``) holding its component.

    Raises when no pipeline in ``pipes`` holds a requested component (for
    example ``transformer_ref`` on a t2va/fl2va server).
    """
    for lora in loras:
        holders = [
            pipe.components[lora.component]
            for pipe in pipes
            if pipe is not None and pipe.components.get(lora.component) is not None
        ]
        if not holders:
            loaded = sorted(
                {
                    name
                    for pipe in pipes
                    if pipe is not None
                    for name, value in pipe.components.items()
                    if isinstance(value, nn.Module)
                }
            )
            raise ValueError(
                f"--lora {lora.component}={lora.path}: no loaded component "
                f"{lora.component!r} (loaded modules: {loaded})"
            )
        factors, network_alpha = load_lora_factors(lora, key_format=key_format)
        for component in holders:
            count = fuse_lora(
                component, factors, scale=lora.scale, network_alpha=network_alpha
            )
        logger.info(
            f"lora: fused {lora.path} into {lora.component} "
            f"({count} linears, scale={lora.scale}, alpha={network_alpha})"
        )
