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
"""Per-layer CUDA graphs for the decode rows of a V4.1 MIXED round.

A MIXED round attends its prefill rows in the eager attention break and, in the
same break, its decode rows through the DECODE attention (index selection, SWA
write, sparse attention). The decode half is the same fixed-shape work the
decode graphs record, so it is recorded once per layer and decode batch size and
replayed from the break: the host pays one replay and a few row copies instead
of about twenty launches per layer.

The graphs read the backend's persistent decode view of their batch size
(``DeepseekV41AttentionBackend._decode_view``), which a MIXED round refreshes
from its decode rows like a pure decode round does, and static row buffers this
module owns. A layer's graph hands its selection to the layers that reuse it
through tensors of the capture, so every graph of one batch size stays alive
together, and the tensors they share are held in ``keepalive``.
"""

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch

from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import V41_HEAD_DIM


@dataclass(frozen=True)
class V41MixedDecodeLayer:
    """What one layer's decode-row attention call needs, fixed for the process.

    Attributes:
        layer_id: Backbone layer index.
        q_heads: Local query heads of the layer's ``q`` rows ``[rows, heads, dim]``.
        q_dim: Head dimension of ``q``.
        dtype: Activation dtype of ``q``, the SWA rows and the index rows.
        index_heads: Index heads of the layer's index projections, or ``None``
            for a layer without them (Reuse and SWA-only layers).
        index_dim: Head dimension of the index query, ``None`` with
            ``index_heads``.
        attn_sink: The kernel's attention sink for this layer.
        softmax_scale: Attention softmax scale.
        swa_rope_cache: RoPE table the backend's SWA write applies, or ``None``.
        swa_norm_weight: SWA norm weight the backend's SWA write applies, or
            ``None``.
        swa_norm_eps: Epsilon of that norm.
        index_process_group: Process group of a sharded indexer, or ``None``.
        out_rope_cache: Inverse RoPE table fused into the attention, or ``None``.
    """

    layer_id: int
    q_heads: int
    q_dim: int
    dtype: torch.dtype
    index_heads: int | None
    index_dim: int | None
    attn_sink: torch.Tensor
    softmax_scale: float
    swa_rope_cache: torch.Tensor | None
    swa_norm_weight: torch.Tensor | None
    swa_norm_eps: float | None
    index_process_group: object | None
    out_rope_cache: torch.Tensor | None


@runtime_checkable
class MixedDecodeAttentionModel(Protocol):
    """A model whose layers can attend a MIXED round's decode rows from graphs."""

    def mixed_decode_layers(self) -> list[V41MixedDecodeLayer]:
        """The attention layers in backbone order, one entry per layer."""
        ...


@runtime_checkable
class MixedDecodeGraphBackend(Protocol):
    """An attention backend that records the decode rows of a MIXED round."""

    def capture_mixed_decode_graphs(
        self,
        graph_bs: int,
        layers: list[V41MixedDecodeLayer],
        *,
        stream: torch.cuda.Stream,
        pool: tuple[int, int],
    ) -> None:
        """Record ``layers`` for ``graph_bs`` requests right after their decode graph."""
        ...


@dataclass
class _LayerGraph:
    graph: torch.cuda.CUDAGraph
    out: torch.Tensor
    has_index: bool


@dataclass
class _GraphSet:
    """The graphs of one decode batch size and the row buffers they read."""

    rows: int
    q: torch.Tensor
    swa: torch.Tensor
    index_q: torch.Tensor | None
    index_weights: torch.Tensor | None
    layers: dict[int, _LayerGraph] = field(default_factory=dict)
    # Tensors a layer's graph made and later layers' graphs read (selections,
    # index geometry). Dropping them would free the capture's memory to the
    # pool, where other graphs' replays would overwrite them between layers.
    keepalive: list[object] = field(default_factory=list)


class V41MixedDecodeGraphs:
    """Recorded decode-row attention graphs, keyed by decode batch size."""

    def __init__(self) -> None:
        self._sets: dict[int, _GraphSet] = {}

    def __bool__(self) -> bool:
        return bool(self._sets)

    def clear(self) -> None:
        self._sets.clear()

    def smallest_batch(self, decodes: int) -> int | None:
        """The smallest recorded batch size holding ``decodes`` requests."""
        return next((bs for bs in sorted(self._sets) if bs >= decodes), None)

    def begin(
        self,
        graph_bs: int,
        rows: int,
        layers: list[V41MixedDecodeLayer],
        device: torch.device,
    ) -> None:
        """Allocate the row buffers of ``graph_bs`` requests.

        Args:
            graph_bs: Decode batch size of the graphs to record.
            rows: Query rows of that batch (``graph_bs`` times the verify width).
            layers: Every layer that will get a graph.
            device: Device of the buffers.
        """
        if graph_bs in self._sets:
            raise RuntimeError(f"mixed decode graphs of batch {graph_bs} exist")
        first = layers[0]
        indexed = [layer for layer in layers if layer.index_heads is not None]
        for layer in layers:
            if (layer.q_heads, layer.q_dim, layer.dtype) != (
                first.q_heads,
                first.q_dim,
                first.dtype,
            ):
                raise ValueError("V4.1 mixed decode layers disagree on the query rows")
        for layer in indexed:
            if (layer.index_heads, layer.index_dim) != (
                indexed[0].index_heads,
                indexed[0].index_dim,
            ):
                raise ValueError("V4.1 mixed decode layers disagree on the index rows")
        index_q = index_weights = None
        # Ordinary tensors, not inference tensors: the rows are written by every
        # forward, whether or not it runs in inference mode.
        with torch.inference_mode(False):
            if indexed:
                index_q = torch.zeros(
                    (rows, indexed[0].index_heads, indexed[0].index_dim),
                    dtype=first.dtype,
                    device=device,
                )
                index_weights = torch.zeros(
                    (rows, indexed[0].index_heads), dtype=first.dtype, device=device
                )
            self._sets[graph_bs] = _GraphSet(
                rows=rows,
                q=torch.zeros(
                    (rows, first.q_heads, first.q_dim),
                    dtype=first.dtype,
                    device=device,
                ),
                swa=torch.zeros((rows, V41_HEAD_DIM), dtype=first.dtype, device=device),
                index_q=index_q,
                index_weights=index_weights,
            )

    def inputs(
        self, graph_bs: int, layer: V41MixedDecodeLayer
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """The static rows the graph of ``layer`` reads while it is recorded."""
        s = self._sets[graph_bs]
        has_index = layer.index_heads is not None
        return (
            s.q,
            s.swa,
            s.index_q if has_index else None,
            s.index_weights if has_index else None,
        )

    def add(
        self,
        graph_bs: int,
        layer: V41MixedDecodeLayer,
        graph: torch.cuda.CUDAGraph,
        out: torch.Tensor,
        keepalive: list[object],
    ) -> None:
        s = self._sets[graph_bs]
        s.layers[layer.layer_id] = _LayerGraph(
            graph, out, layer.index_heads is not None
        )
        s.keepalive.extend(keepalive)

    def replay(
        self,
        graph_bs: int,
        layer_id: int,
        q: torch.Tensor,
        swa: torch.Tensor,
        index_q: torch.Tensor | None,
        index_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        """Attend one layer's decode rows from its graph.

        Args:
            graph_bs: A batch size ``smallest_batch`` returned.
            layer_id: Backbone layer index.
            q: ``[n, heads, dim]`` query rows of the live decode requests.
            swa: ``[n, 512]`` SWA rows.
            index_q: ``[n, index_heads, index_dim]`` index query, or ``None``
                for a layer without index projections.
            index_weights: ``[n, index_heads]`` index weights, or ``None``.

        Returns:
            ``[n, heads, dim]`` attention output; a view of the graph's output
            buffer, valid until the layer's next replay.
        """
        s = self._sets[graph_bs]
        entry = s.layers[layer_id]
        n = q.shape[0]
        if (
            n > s.rows
            or q.shape[1:] != s.q.shape[1:]
            or q.dtype != s.q.dtype
            or swa.shape != (n, V41_HEAD_DIM)
        ):
            raise ValueError(
                f"V4.1 mixed decode rows {tuple(q.shape)}/{tuple(swa.shape)} "
                f"do not fit the graph of {s.rows} rows {tuple(s.q.shape[1:])}"
            )
        if entry.has_index != (index_q is not None) or entry.has_index != (
            index_weights is not None
        ):
            raise ValueError(
                f"V4.1 layer {layer_id} index projections disagree with its graph"
            )
        s.q[:n].copy_(q)
        s.swa[:n].copy_(swa)
        if entry.has_index:
            if (
                index_q.shape[1:] != s.index_q.shape[1:]
                or index_weights.shape[1:] != s.index_weights.shape[1:]
                or index_q.shape[0] != n
                or index_weights.shape[0] != n
                or index_q.dtype != s.index_q.dtype
                or index_weights.dtype != s.index_weights.dtype
            ):
                raise ValueError(
                    f"V4.1 layer {layer_id} index rows do not fit its graph"
                )
            s.index_q[:n].copy_(index_q)
            s.index_weights[:n].copy_(index_weights)
        entry.graph.replay()
        return entry.out[:n]
