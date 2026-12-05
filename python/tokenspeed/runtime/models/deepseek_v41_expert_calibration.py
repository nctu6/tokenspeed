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

"""Routed-expert subsets of DeepSeek V4.1 and the calibration that picks them.

A model built with fewer routed experts than its checkpoint
(``n_routed_experts`` < ``num_checkpoint_experts``) keeps, per layer, the
checkpoint experts ``routed_expert_ids[layer]`` (``routed_expert_ids_file``),
or the first ``n_routed_experts`` without such a file. The router keeps the
rows of the kept experts, so it picks among them.

Calibration (``routing_calibration_file``) measures which experts the full
model uses. Every checkpoint expert of a layer stays in pinned host memory,
this rank's slice of its intermediate dimension only, and the layer routes
over all of them with the checkpoint router. The routed experts then run
from those host copies: each one used by the batch is copied to the GPU,
dequantized to BF16 and applied, so the layer output, and every later
layer's input, is the full model's. Per layer and checkpoint expert the
statistics sum the tokens routed and their routing weights; rank 0 rewrites
the file after every forward. ``select`` turns it into a
``routed_expert_ids_file``:

    python -m tokenspeed.runtime.models.deepseek_v41_expert_calibration \\
        select NUM_EXPERTS OUT.json STATS.json [STATS.json ...]

with one statistics file per kind of traffic; each counts equally. Check a
subset on the served tasks: one picked from chat and code alone kept 74% of
their routing weight and lost most of the model's arithmetic.

Calibration runs eager: it reads the routed counts on the host.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from tokenspeed.runtime.layers.quantization.mxfp4 import dequantize_mxfp4_to_bf16

# MXFP4: two E2M1 codes per byte, one E8M0 scale per 32 values.
_GROUP = 32


def load_routed_expert_ids(
    path: str,
    *,
    num_layers: int,
    num_experts: int,
    num_checkpoint_experts: int,
) -> list[list[int]]:
    """Read and validate a ``routed_expert_ids_file``.

    Args:
        path: JSON with ``routed_expert_ids``, one list of checkpoint expert
            ids per layer (as ``select`` writes).
        num_layers: Decoder layers of the model.
        num_experts: Routed experts the model builds per layer.
        num_checkpoint_experts: Routed experts per layer of the checkpoint.

    Returns:
        Per layer, the kept checkpoint expert ids in ascending order; slot
        ``i`` of the layer holds checkpoint expert ``ids[i]``.
    """
    with open(path) as handle:
        data = json.load(handle)
    if data.get("num_checkpoint_experts") != num_checkpoint_experts:
        raise ValueError(
            f"{path}: written for {data.get('num_checkpoint_experts')} "
            f"checkpoint experts, the checkpoint has {num_checkpoint_experts}"
        )
    layers = data["routed_expert_ids"]
    if len(layers) != num_layers:
        raise ValueError(f"{path}: {len(layers)} layers, the model has {num_layers}")
    result = []
    for layer, ids in enumerate(layers):
        if len(ids) != num_experts or len(set(ids)) != num_experts:
            raise ValueError(
                f"{path}: layer {layer} lists {len(ids)} ids "
                f"({len(set(ids))} distinct), the model keeps {num_experts}"
            )
        if not all(isinstance(i, int) and 0 <= i < num_checkpoint_experts for i in ids):
            raise ValueError(
                f"{path}: layer {layer} has ids outside 0..{num_checkpoint_experts - 1}"
            )
        result.append(sorted(ids))
    return result


class RoutingStatistics:
    """Tokens and routing weight per layer and checkpoint expert.

    ``record`` accumulates on the device; ``dump`` writes the totals.
    """

    def __init__(self, path: str, num_layers: int, num_experts: int, device) -> None:
        self.path = path
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.tokens = torch.zeros(
            num_layers, num_experts, dtype=torch.int64, device=device
        )
        self.weights = torch.zeros(
            num_layers, num_experts, dtype=torch.float64, device=device
        )
        # Rows seen by layer 0, the number of token forwards.
        self.rows = 0

    def record(
        self, layer: int, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> None:
        ids = topk_ids.flatten().long()
        self.tokens[layer].index_add_(0, ids, torch.ones_like(ids))
        self.weights[layer].index_add_(0, ids, topk_weights.flatten().double())
        if layer == 0:
            self.rows += topk_ids.shape[0]

    def dump(self) -> None:
        data = {
            "num_checkpoint_experts": self.num_experts,
            "rows": self.rows,
            "tokens": self.tokens.tolist(),
            "weights": self.weights.tolist(),
        }
        partial = f"{self.path}.partial"
        with open(partial, "w") as handle:
            json.dump(data, handle)
        os.replace(partial, self.path)


class HostRoutedExperts:
    """One layer's checkpoint experts in pinned host memory, run from there.

    Each holds this rank's ``tp_rank`` slice of the intermediate dimension,
    so the output is the rank's partial sum, as the routed-expert kernels
    return it before the layer's all-reduce.
    """

    def __init__(
        self,
        *,
        layer: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        tp_rank: int,
        tp_size: int,
        swiglu_limit: float | None,
        statistics: RoutingStatistics,
        last_layer: bool,
        dumps: bool,
    ) -> None:
        if intermediate_size % (tp_size * _GROUP):
            raise ValueError(
                f"moe_intermediate_size {intermediate_size} does not split into "
                f"{tp_size} slices of whole {_GROUP}-value scale groups"
            )
        if hidden_size % _GROUP:
            raise ValueError(f"hidden_size {hidden_size} is not a multiple of {_GROUP}")
        self.layer = layer
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.local_size = intermediate_size // tp_size
        self.tp_rank = tp_rank
        self.swiglu_limit = swiglu_limit
        self.statistics = statistics
        self.last_layer = last_layer
        self.dumps = dumps
        local, hidden = self.local_size, hidden_size

        # Explicitly on the CPU: the model is built under a device context.
        def pinned(*shape):
            return torch.empty(shape, dtype=torch.uint8, device="cpu", pin_memory=True)

        # w1 rows then w3 rows of the slice; w2 columns of the slice.
        self.w13 = pinned(num_experts, 2 * local, hidden // 2)
        self.w13_scale = pinned(num_experts, 2 * local, hidden // _GROUP)
        self.w2 = pinned(num_experts, hidden, local // 2)
        self.w2_scale = pinned(num_experts, hidden, local // _GROUP)
        self.loaded = torch.zeros(num_experts, 3, 2, dtype=torch.bool, device="cpu")
        # The checkpoint router, every expert: [E, hidden] FP32 and [E] biases.
        self.gate_weight: torch.Tensor | None = None
        self.bias: torch.Tensor | None = None
        self.bias_vl: torch.Tensor | None = None

    def store(self, expert: int, projection: str, field: str, tensor: torch.Tensor):
        """Keep this rank's slice of one checkpoint tensor.

        Args:
            expert: Checkpoint expert id.
            projection: ``w1``, ``w3`` or ``w2``.
            field: ``weight`` (packed E2M1 codes) or ``scale`` (E8M0).
            tensor: The full checkpoint tensor, ``[N, K / 2]`` or ``[N, K / 32]``.
        """
        tensor = tensor.view(torch.uint8)
        local, start = self.local_size, self.tp_rank * self.local_size
        per_byte = 2 if field == "weight" else _GROUP
        if projection == "w2":
            target = self.w2 if field == "weight" else self.w2_scale
            target[expert].copy_(
                tensor[:, start // per_byte : (start + local) // per_byte]
            )
        else:
            target = self.w13 if field == "weight" else self.w13_scale
            rows = slice(0, local) if projection == "w1" else slice(local, 2 * local)
            target[expert, rows].copy_(tensor[start : start + local])
        self.loaded[
            expert, ("w1", "w3", "w2").index(projection), int(field == "scale")
        ] = True

    def store_router(self, field: str, tensor: torch.Tensor, device) -> None:
        """Keep the checkpoint router: ``weight`` [E, hidden], ``bias``, ``bias_vl``."""
        tensor = tensor.to(device=device, dtype=torch.float32)
        if field == "weight":
            self.gate_weight = tensor
        elif field == "bias":
            self.bias = tensor
        else:
            self.bias_vl = tensor

    def missing(self) -> list[str]:
        """Checkpoint tensors not stored, for the loader's coverage check."""
        names = []
        for expert, projection, scale in (~self.loaded).nonzero().tolist():
            field = "scale" if scale else "weight"
            names.append(
                f"layers.{self.layer}.ffn.experts.{expert}."
                f"{('w1', 'w3', 'w2')[projection]}.{field}"
            )
        if self.gate_weight is None or self.bias is None:
            names.append(f"layers.{self.layer}.ffn.gate.weight/bias")
        return names

    def routing_inputs(
        self, hidden_states: torch.Tensor, image_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Router logits over every checkpoint expert and the correction bias."""
        logits = F.linear(hidden_states.float(), self.gate_weight)
        bias = self.bias
        if self.bias_vl is not None and image_mask is not None:
            bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
        return logits, bias

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """This rank's partial routed output, FP32 ``[T, hidden]``."""
        self.statistics.record(self.layer, topk_ids, topk_weights)
        device = hidden_states.device
        flat_ids = topk_ids.flatten().long()
        order = torch.argsort(flat_ids, stable=True)
        rows = order // topk_ids.shape[1]
        weights = topk_weights.flatten().float()[order]
        counts = torch.bincount(flat_ids, minlength=self.num_experts).tolist()
        out = torch.zeros(
            hidden_states.shape[0], self.hidden_size, dtype=torch.float32, device=device
        )
        start = 0
        for expert, count in enumerate(counts):
            if count == 0:
                continue
            index = rows[start : start + count]
            weight = weights[start : start + count, None]
            start += count
            w13 = dequantize_mxfp4_to_bf16(
                self.w13[expert].to(device, non_blocking=True),
                self.w13_scale[expert].to(device, non_blocking=True),
            )
            w2 = dequantize_mxfp4_to_bf16(
                self.w2[expert].to(device, non_blocking=True),
                self.w2_scale[expert].to(device, non_blocking=True),
            )
            # The checkpoint's expert: up clamped on both sides, gate from above.
            gate, up = (hidden_states[index] @ w13.t()).float().chunk(2, dim=-1)
            if self.swiglu_limit:
                up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
                gate = gate.clamp(max=self.swiglu_limit)
            act = (F.silu(gate) * up * weight).to(hidden_states.dtype)
            out.index_add_(0, index, (act @ w2.t()).float())
        if self.last_layer and self.dumps:
            self.statistics.dump()
        return out


def select_routed_experts(sources: Sequence[dict], num_experts: int) -> dict:
    """Each layer's ``num_experts`` experts with the most routing weight.

    Every source (a calibration run's statistics, one per kind of traffic)
    counts equally: its per-layer weights are normalized to sum to one before
    they are added, so a source with fewer tokens is not outvoted.

    Returns a ``routed_expert_ids_file`` body. ``weight_kept`` gives per
    source and layer the fraction of that source's routing weight on the kept
    experts.
    """
    if not sources:
        raise ValueError("select needs at least one calibration source")
    total = sources[0]["num_checkpoint_experts"]
    num_layers = len(sources[0]["weights"])
    for source in sources:
        if (
            source["num_checkpoint_experts"] != total
            or len(source["weights"]) != num_layers
        ):
            raise ValueError("calibration sources describe different models")
    if not 0 < num_experts <= total:
        raise ValueError(f"num_experts must be in 1..{total}")
    ids = []
    for layer in range(num_layers):
        score = [0.0] * total
        for source in sources:
            weights = source["weights"][layer]
            norm = sum(weights)
            if norm <= 0:
                raise ValueError(
                    f"a calibration source routed nothing in layer {layer}"
                )
            for e in range(total):
                score[e] += weights[e] / norm
        ids.append(
            sorted(sorted(range(total), key=lambda e: (-score[e], e))[:num_experts])
        )
    weight_kept = [
        [
            sum(source["weights"][layer][e] for e in ids[layer])
            / sum(source["weights"][layer])
            for layer in range(num_layers)
        ]
        for source in sources
    ]
    return {
        "num_checkpoint_experts": total,
        "calibration_rows": [source["rows"] for source in sources],
        "routed_expert_ids": ids,
        "weight_kept": weight_kept,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select", help="write a routed_expert_ids_file")
    select.add_argument("num_experts", type=int, help="experts to keep per layer")
    select.add_argument("out", help="routed_expert_ids_file to write")
    select.add_argument(
        "stats",
        nargs="+",
        help="routing_calibration_file of each source, weighted equally",
    )
    args = parser.parse_args(argv)
    sources = []
    for path in args.stats:
        with open(path) as handle:
            sources.append(json.load(handle))
    result = select_routed_experts(sources, args.num_experts)
    with open(args.out, "w") as handle:
        json.dump(result, handle)
    for path, kept in zip(args.stats, result["weight_kept"]):
        print(
            f"{path}: routing weight kept per layer min {min(kept):.3f}, "
            f"mean {sum(kept) / len(kept):.3f}"
        )


if __name__ == "__main__":
    main()
