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

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention.mha import (
    mha_decode_schedule,
    mha_decode_takes_schedule,
    mha_decode_with_kvcache,
    mha_extend_with_kvcache,
    mha_extend_with_kvcache_capturable,
    mha_plan,
    mha_prefill,
)
from tokenspeed_kernel.ops.attention.tree import tree_window_attention
from tokenspeed_kernel.ops.quantization import quantize_mxfp8
from tokenspeed_kernel.ops.tuning import is_warming_up

from tokenspeed.runtime.configs.model_config import AttentionArch
from tokenspeed.runtime.execution.breakable_cuda_graph import slice_to_real_tokens
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.base import (
    DecodeKVView,
    reject_query_shard,
)
from tokenspeed.runtime.layers.attention.backends.paged.base import (
    PagedAttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
    TreeCascadeRows,
)
from tokenspeed.runtime.layers.attention.backends.support import TreeSupport
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.registry import register_backend

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.paged_attention import PagedAttention


_KERNEL_SOLUTION_BY_BACKEND = {
    "mha": None,
    "fa3": "fa3",
    "fa4": "fa4",
    "triton": "triton",
    "flashinfer": "flashinfer",
}


def _fp8_scale_kwargs(layer: PagedAttention) -> dict:
    """The per-tensor scales an FP8 cache was written with, for the kernel's read."""
    scales = layer.fp8_kv_scales
    return {} if scales is None else {"fp8_kv_scales": (scales.k, scales.v)}


def _slice_extend_inputs(metadata, *tensors):
    """Remove prefill-graph padding rows before calling an attention kernel.

    The live cu-seqlens describe only real tokens. Some kernels tolerate extra
    zero rows, but others still derive work from the tensor shape. Use the
    pinned CPU mirror (sync-free) so every solution receives the same exact-row
    contract. No-op on normal unpadded forwards.
    """
    return slice_to_real_tokens(metadata.cu_extend_seq_lens_cpu[-1], *tensors)


@dataclass(kw_only=True)
class MHAExtendMetadata:
    # Device-side metadata:
    # - seq_lens: total length after this step
    # - extend_seq_lens: length of new tokens
    #   cu_extend_seq_lens: the cumsum version of extend_seq_lens
    #   cu_seqlens_kv: the cumsum version of seq_lens
    # - extend_prefix_lens: length of the cached prefix tokens
    # seq_lens[i] = extend_prefix_lens[i] + extend_seq_lens[i]
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    extend_seq_lens: torch.Tensor
    cu_extend_seq_lens: torch.Tensor
    cu_seqlens_kv: torch.Tensor
    extend_prefix_lens: torch.Tensor
    extend_seq_lens_cpu: list[int]
    cu_extend_seq_lens_cpu: list[int]
    # Host mirror of seq_lens (prefix + extend) for sync-free FlashInfer plan.
    cache_seqlens_cpu: list[int]
    max_extend_seq_len: int
    # Bound on seq_lens for the cached-prefix kernel, which may size its work
    # (e.g. split counts) from it: the longest request when every length is
    # known on the host, else the context limit.
    max_seqlen_k: int
    # Mixed target queries are cache-backed even when the leading prefills
    # have no prefix; the fresh-prefill path must not discard decode history.
    is_mixed: bool
    max_extend_prefix_len: int = 0
    # FlashInfer FA2 plan cache: lifecycle = one forward (cleared next init).
    plan_cache: dict = field(default_factory=dict)
    # A captured prefill shape's fixed-address storage (capacity prefill):
    # every request slot of the shape, an unused one with no query rows, and
    # max_extend_seq_len the shape's token capacity. The extend fields then
    # cover the prefill chunks only; decode_rows holds the decode windows.
    capacity: bool = False
    decode_rows: _CapacityDecodeRows | None = None


@dataclass(frozen=True, kw_only=True)
class _CapacityDecodeRows:
    """A captured prefill shape's decode windows, attended by the decode
    kernel at the full window width.

    Slot ``i`` holds the ``i``-th decode request of a MIXED round (unused
    slots: an empty-cache stand-in whose rows go nowhere). ``gather`` maps
    each slot's window row to the forward row it reads (a row past the
    request's kept ones reads its last kept row), and ``scatter`` to the
    forward row it writes, or the trash row past the token capacity.
    """

    page_table: torch.Tensor  # [slots, pages]
    seq_lens: torch.Tensor  # [slots]: each window's end
    gather: torch.Tensor  # [slots * width] int64
    scatter: torch.Tensor  # [slots * width] int64
    width: int


@dataclass(frozen=True, kw_only=True)
class _LiveRequests:
    """One forward's per-request inputs as init_forward_metadata received them."""

    num_extends: int
    seq_lens: torch.Tensor
    page_table: torch.Tensor
    extend_seq_lens: torch.Tensor
    extend_seq_lens_cpu: torch.Tensor
    extend_prefix_lens_cpu: torch.Tensor


@dataclass(kw_only=True)
class MHADecodeMetadata:
    page_table: torch.Tensor
    seq_lens: torch.Tensor


class MHAAttnBackend(PagedAttentionBackend):
    """Standard MHA leaf routed through tokenspeed_kernel attention APIs.

    Full-attention decode calls whose shape takes a split schedule
    (``mha_decode_takes_schedule``, e.g. speculative verify on gfx950) read
    one schedule per forward from ``decode_schedule_buf``. Like the layers'
    shared sparse top-k, the first such layer computes it in place from the
    step's lengths (``mha_decode_schedule``), inside the captured graph
    under replay, and the rest reuse it; each decode metadata build marks it
    stale.
    """

    # Every kernel call site forwards layer.sliding_window_size.
    supports_layer_sliding_window: bool = True
    # Set from the resolved kernel solution in __init__: a token sink reaches
    # only the Triton decode leaf, so a backend pinned to another solution
    # cannot serve one and says so before a layer declares a sink.
    supports_layer_window_sink: bool = False

    def __init__(self, config: AttnConfig, spec: MHAConfig, *, kernel_page_size: int):
        super().__init__(config, spec, kernel_page_size=kernel_page_size)
        # Map the selected backend to the corresponding kernel solution string.
        backend_name = spec.backend_name or "mha"
        self.kernel_solution = _KERNEL_SOLUTION_BY_BACKEND[backend_name]
        # ``None`` leaves selection free, so the sink-capable leaf is reachable;
        # a pinned solution must be the one that declares the trait.
        self.supports_layer_window_sink = self.kernel_solution in (None, "triton")

        self.skip_softmax_threshold = spec.skip_softmax_threshold

        self.tp_q_head_num = max(spec.num_attention_heads // spec.attn_tp_size, 1)
        self.tp_kv_head_num = max(spec.num_kv_heads // spec.attn_tp_size, 1)
        self.qkv_dtype = config.dtype
        self.kv_cache_dtype = config.kv_cache_dtype
        self.is_mxfp8 = bool(config.kv_cache_mxfp8)
        # mxfp8 shares the fp8 storage dtype but uses block scales; keep it off
        # the per-tensor casts
        self.is_fp8 = (
            self.kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            and not self.is_mxfp8
        )
        # Triton (and flashinfer paged) read fp8 KV and upcast to the query
        # dtype in-kernel. Casting Q to fp8 loses accuracy, forces an
        # all-fp8 signature Triton does not declare, and with empty_like(q)
        # would return e4m3 activations. Only fa3/fa4 need an fp8 query.
        self.cast_query_to_fp8 = self.kernel_solution in ("fa3", "fa4")
        self._plan_dtype = (
            torch.float8_e4m3fn
            if self.is_mxfp8
            else (
                self.kv_cache_dtype
                if self.is_fp8 and self.cast_query_to_fp8
                else self.qkv_dtype
            )
        )
        # Legacy single-head_dim binder (tests / callers). Prefer _plan_for_layer.
        self.plan = partial(
            mha_plan,
            dtype=self._plan_dtype,
            head_dim=self.head_dim,
            return_lse=False,
            solution=self.kernel_solution,
        )
        # F3c: Gemma-4 mixes head_dim 256/512; cache plans per layer head_dim.
        self._plan_by_head_dim: dict[tuple, dict] = {}
        # DFLASH draft: the whole block in one decode forward, with one
        # decode metadata entry per block position and uniform non-causal
        # seq_lens (block_decode_expansion).
        self.draft_block_decode = bool(config.draft_block_decode)

        self.forward_decode_metadata: MHADecodeMetadata | None = None
        self.forward_extend_metadata: MHAExtendMetadata | None = None
        # MIXED round: the decode requests that follow the extend requests.
        # Their KV is already written by the prologue; they attend through the
        # paged decode kernel over this eager (non-graph) view.
        self.mixed_decode_metadata: MHADecodeMetadata | None = None
        # The per-forward split schedule (see the class docstring), whether
        # this forward's first schedule-reading layer has yet to compute it,
        # and which (layer, query rows per request) calls read it.
        self.decode_schedule_buf: torch.Tensor | None = None
        self._schedule_stale = True
        self._layer_reads_schedule: dict[tuple[int, int], bool] = {}
        # Capacity prefill: the extend metadata init_forward_metadata built
        # for this forward, each captured (token capacity, requests) shape's
        # fixed-address copy of it, the pool those were captured against, and
        # which layer configurations' extend kernel a graph can record.
        self._live_extend_metadata: MHAExtendMetadata | None = None
        self._live_requests: _LiveRequests | None = None
        # A packed MIXED round: the window rows each decode request keeps.
        self._packed_verify_counts: torch.Tensor | None = None
        self._packed_verify_rows = 0
        self._capacity_extend: dict[tuple[int, int], MHAExtendMetadata] = {}
        self._capacity_pool: CachePool | None = None
        self._extend_capturable: dict[tuple[int, bool, bool, bool], bool] = {}

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        super()._publish_cache_pool(cache_pool)
        self.forward_decode_metadata = None
        self.forward_extend_metadata = None
        self.mixed_decode_metadata = None
        self.decode_schedule_buf = None
        self._live_extend_metadata = None
        self._live_requests = None
        self._packed_verify_counts = None
        # Captured shapes belong to the old pool's graphs.
        self._capacity_extend = {}
        self._capacity_pool = None

    def init_cuda_graph_state(self, max_bs: int) -> None:
        super().init_cuda_graph_state(max_bs)
        # One header row and one row per request (mha_decode_schedule).
        self.decode_schedule_buf = torch.zeros(
            (self.seq_lens_buf.shape[0] + 1, 2), dtype=torch.int32, device=self.device
        )

    def supports_narrowed_draft_decode(self, forward_mode: ForwardMode) -> bool:
        # Decode metadata exists only in decode rounds.
        return forward_mode.is_decode()

    def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:
        # Both reads hand them to the kernel (_fp8_scale_kwargs).
        return True

    def decode_kv_view(
        self, layer: PagedAttention, token_to_kv_pool
    ) -> DecodeKVView | None:
        # A sliding window reads the cache through the page table alone; full
        # layers' verify decode takes a split schedule, and scaled caches more.
        # A bound draft tree attends through its mask (forward_decode's tree
        # cascade), which the view does not carry.
        metadata = self.forward_decode_metadata
        if (
            metadata is None
            or not self.is_fp8
            or layer.fp8_kv_scales is not None
            or layer.sliding_window_size < 0
            or self.draft_block_decode
            or self.tree_verify is not None
            or self.tree_lane_step_active
        ):
            return None
        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        return DecodeKVView(
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.page_table,
            seq_lens=metadata.seq_lens,
            max_seqlen_k=self.max_context_len,
        )

    def query_dtype(
        self, layer: PagedAttention, forward_mode: ForwardMode, activation: torch.dtype
    ) -> torch.dtype:
        # Decode reads an FP8 cache with FP8 queries. A fresh prefill attends
        # the activation-dtype K/V rows instead, so extend converts its own.
        # Only fa3/fa4 take an FP8 query (cast_query_to_fp8); the other
        # leaves upcast the FP8 cache to the activation dtype in-kernel.
        if self.is_fp8 and self.cast_query_to_fp8 and forward_mode.is_decode():
            return self.kv_cache_dtype
        return activation

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def init_forward_metadata(
        self,
        bs: int,
        num_extends: int,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_with_prefix: bool,
        query_shard: QueryShardPlan | None,
        page_table_cpu: torch.Tensor | None,
        **kwargs,
    ) -> None:
        reject_query_shard(query_shard, "MHAAttnBackend")
        del page_table_cpu
        # Every request's inputs, which a MIXED round's capacity metadata
        # covers (prefill chunks, then each decode request's window).
        self._live_requests = _LiveRequests(
            num_extends=num_extends,
            seq_lens=seq_lens[:bs],
            page_table=page_table[:bs],
            extend_seq_lens=extend_seq_lens[:num_extends],
            extend_seq_lens_cpu=extend_seq_lens_cpu[:num_extends],
            extend_prefix_lens_cpu=extend_prefix_lens_cpu[:num_extends],
        )
        self._packed_verify_counts = None
        if not forward_mode.is_extend_or_mixed():
            raise RuntimeError(
                "MHA decode metadata goes through refresh_decode_metadata; "
                f"init_forward_metadata only serves extend/mixed ({forward_mode})"
            )
        is_mixed = forward_mode.is_mixed()
        # A draft's MIXED metadata is the target's: the prefill rows' chunks,
        # then each decode request's verify window (spec_num_tokens rows over
        # the cache the target's verify wrote). A chain drafter's first step
        # runs exactly those rows; a block drafter refreshes decode metadata
        # and publishes its own window before its forward.
        if is_mixed and not 0 < num_extends < bs:
            raise ValueError(
                "MHA mixed metadata requires both prefill and decode requests"
            )

        if forward_mode.is_mixed() and num_extends < bs:
            self.mixed_decode_metadata = MHADecodeMetadata(
                page_table=page_table[num_extends:bs],
                seq_lens=seq_lens[num_extends:bs],
            )
            # The mixed decode rows have their own lengths: a schedule-reading
            # layer recomputes the split schedule for them.
            self._schedule_stale = True
        else:
            self.mixed_decode_metadata = None
        if forward_mode.is_mixed():
            # Extend metadata covers only the leading extend requests.
            bs = num_extends
        page_table = page_table[:bs]
        seq_lens = seq_lens[:bs]
        prefill_prefix_lens = extend_prefix_lens[:num_extends]
        query_lens_cpu = [int(x) for x in extend_seq_lens_cpu[:num_extends].tolist()]
        if is_mixed:
            # The runner supplies extend lengths only for the leading prefill
            # requests. Decode/verify queries follow them in request order and
            # attend a causal suffix of each request's already-written cache.
            query_lens = seq_lens.new_full((bs,), self.spec_num_tokens)
            query_lens[:num_extends] = extend_seq_lens[:num_extends]
            query_lens_cpu.extend([self.spec_num_tokens] * (bs - num_extends))
            prefix_lens = seq_lens - query_lens
        else:
            query_lens = extend_seq_lens[:bs]
            prefix_lens = prefill_prefix_lens
        cu_extend_seq_lens = torch.nn.functional.pad(
            torch.cumsum(query_lens, dim=0, dtype=torch.int32),
            (1, 0),
        )
        cu_extend_seq_lens_cpu = [0]
        for length in query_lens_cpu:
            cu_extend_seq_lens_cpu.append(cu_extend_seq_lens_cpu[-1] + length)
        cu_seqlens_kv = torch.nn.functional.pad(
            torch.cumsum(seq_lens, dim=0, dtype=torch.int32),
            (1, 0),
        )
        prefix_cpu = [int(x) for x in extend_prefix_lens_cpu[:bs].tolist()]
        cache_seqlens_cpu = [prefix_cpu[i] + extend_seq_lens_cpu[i] for i in range(bs)]
        # Mixed batches keep the context limit: their decode lengths live only
        # on the device.
        max_seqlen_k = self.max_context_len
        if not is_mixed:
            max_seqlen_k = int(
                (
                    extend_prefix_lens_cpu[:num_extends]
                    + extend_seq_lens_cpu[:num_extends]
                )
                .max()
                .item()
            )
        self.forward_extend_metadata = MHAExtendMetadata(
            page_table=page_table[:bs],
            seq_lens=seq_lens,
            extend_seq_lens=query_lens,
            cu_extend_seq_lens=cu_extend_seq_lens,
            cu_seqlens_kv=cu_seqlens_kv,
            extend_prefix_lens=prefix_lens,
            extend_seq_lens_cpu=query_lens_cpu,
            cu_extend_seq_lens_cpu=cu_extend_seq_lens_cpu,
            cache_seqlens_cpu=cache_seqlens_cpu,
            max_extend_seq_len=max(query_lens_cpu),
            max_seqlen_k=max_seqlen_k,
            is_mixed=is_mixed,
            # Only prefills have a host prefix mirror. Mixed batches always
            # use cached attention, without reading decode lengths back to CPU.
            max_extend_prefix_len=int(
                extend_prefix_lens_cpu[:num_extends].max().item()
            ),
            plan_cache={},
        )
        self._live_extend_metadata = self.forward_extend_metadata

    # ------------------------------------------------------------------
    # Capacity prefill (docs/design/unified_path.md, "Full attention inside
    # the prefill graph")
    # ------------------------------------------------------------------

    def _extend_kernel_capturable(
        self, head_dim: int, window_left: int, logit_cap: float, sinks: bool
    ) -> bool:
        key = (head_dim, window_left >= 0, logit_cap != 0.0, sinks)
        capturable = self._extend_capturable.get(key)
        if capturable is None:
            capturable = mha_extend_with_kvcache_capturable(
                q_dtype=self.qkv_dtype,
                kv_dtype=self.kv_cache_dtype,
                head_dim=head_dim,
                page_size=self.kernel_page_size,
                is_causal=True,
                logit_cap=key[2],
                sinks=sinks,
                sliding_window=key[1],
                solution=self.kernel_solution,
            )
            self._extend_capturable[key] = capturable
        return capturable

    def admits_prefill_graph(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode
    ) -> bool:
        # Target extends and MIXED rounds over a dense cache of the query
        # dtype: FP8 caches add scale planes and query casts, a draft's
        # extend can carry the target's MIXED rows, and a tree verify window
        # attends its tree, not a causal suffix.
        del token_capacity, bs
        return (
            forward_mode.is_extend_or_mixed()
            and (forward_mode.is_extend() or self.tree_verify is None)
            and not self.is_draft
            and self.step_counter is None
            and not self.is_mxfp8
            and not self.is_fp8
            and self._extend_kernel_capturable(self.head_dim, -1, 0.0, False)
        )

    def prepare_prefill_metadata(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode, *, capture: bool
    ) -> bool:
        if not self.admits_prefill_graph(token_capacity, bs, forward_mode):
            return False
        if (
            self._capacity_pool is not None
            and self._capacity_pool is not self.cache_pool
        ):
            raise RuntimeError("cache pool changed without graph release/recapture")
        key = (token_capacity, bs)
        target = self._capacity_extend.get(key)
        if target is None and not capture:
            # An uncaptured shape keeps its live metadata and eager breaks.
            return True
        live = self._live_requests
        if live is None:
            raise RuntimeError("prepare_prefill_metadata before init_forward_metadata")
        # The shape's extend covers the prefill chunks; its decode windows
        # go to the decode kernel (_CapacityDecodeRows).
        source = self._prompt_extend_metadata(live)
        live_bs = live.seq_lens.shape[0]
        num_decodes = live_bs - live.num_extends
        decode_rows = (
            num_decodes * self.spec_num_tokens
            if self._packed_verify_counts is None
            else self._packed_verify_rows
        )
        rows = source.cu_extend_seq_lens_cpu[-1] + decode_rows
        if live_bs > bs or rows > token_capacity:
            raise ValueError(
                f"a ({rows} tokens, {live_bs} requests) forward exceeds the "
                f"({token_capacity}, {bs}) capacity"
            )
        if target is None:
            # Only startup capture grows retained storage.
            target = self._allocate_capacity_extend(token_capacity, bs, source)
            self._capacity_extend[key] = target
            self._capacity_pool = self.cache_pool
        self._refresh_capacity_extend(target, source)
        self._refresh_capacity_decode(
            target.decode_rows, live, source.cu_extend_seq_lens[-1], token_capacity
        )
        self.forward_extend_metadata = target
        return True

    @staticmethod
    def _prompt_extend_metadata(live: _LiveRequests) -> MHAExtendMetadata:
        """The forward's prefill chunks (its leading requests) as an extend."""
        num_extends = live.num_extends
        seq_lens = live.seq_lens[:num_extends]
        query_lens = live.extend_seq_lens.to(torch.int32)
        query_lens_cpu = [int(x) for x in live.extend_seq_lens_cpu.tolist()]
        prefix_cpu = [int(x) for x in live.extend_prefix_lens_cpu.tolist()]
        cu_cpu = [0]
        for length in query_lens_cpu:
            cu_cpu.append(cu_cpu[-1] + length)
        pad = torch.nn.functional.pad
        return MHAExtendMetadata(
            page_table=live.page_table[:num_extends],
            seq_lens=seq_lens,
            extend_seq_lens=query_lens,
            cu_extend_seq_lens=pad(
                torch.cumsum(query_lens, 0, dtype=torch.int32), (1, 0)
            ),
            cu_seqlens_kv=pad(torch.cumsum(seq_lens, 0, dtype=torch.int32), (1, 0)),
            extend_prefix_lens=seq_lens - query_lens,
            extend_seq_lens_cpu=query_lens_cpu,
            cu_extend_seq_lens_cpu=cu_cpu,
            cache_seqlens_cpu=[p + q for p, q in zip(prefix_cpu, query_lens_cpu)],
            max_extend_seq_len=max(query_lens_cpu, default=0),
            max_seqlen_k=max(
                (p + q for p, q in zip(prefix_cpu, query_lens_cpu)), default=0
            ),
            is_mixed=False,
            max_extend_prefix_len=max(prefix_cpu, default=0),
        )

    def _refresh_capacity_decode(
        self,
        target: _CapacityDecodeRows,
        live: _LiveRequests,
        prompt_rows: torch.Tensor,
        token_capacity: int,
    ) -> None:
        """Point a shape's decode slots at this forward's decode windows, in
        place: request ``i`` after the prefill chunks takes slot ``i``, its
        rows starting after the prompt rows and the earlier windows' kept
        rows (all ``width``, or the packed counts)."""
        num_extends = live.num_extends
        num_decodes = live.seq_lens.shape[0] - num_extends
        width = target.width
        target.page_table[:num_decodes].copy_(live.page_table[num_extends:])
        target.page_table[num_decodes:].zero_()
        target.seq_lens[:num_decodes].copy_(live.seq_lens[num_extends:])
        # An unused slot reads a window's worth of the first page; its rows
        # go to the trash row.
        target.seq_lens[num_decodes:].fill_(width)
        native = num_decodes * width
        if num_decodes:
            device = target.gather.device
            counts = (
                torch.full((num_decodes,), width, dtype=torch.int64, device=device)
                if self._packed_verify_counts is None
                else self._packed_verify_counts.to(torch.int64)
            )
            starts = prompt_rows.to(torch.int64) + torch.cumsum(counts, 0) - counts
            column = torch.arange(width, device=device)[None, :]
            kept = column < counts[:, None]
            target.gather[:native].copy_(
                (starts[:, None] + torch.minimum(column, counts[:, None] - 1)).flatten()
            )
            target.scatter[:native].copy_(
                torch.where(kept, starts[:, None] + column, token_capacity).flatten()
            )
        target.gather[native:].zero_()
        target.scatter[native:].fill_(token_capacity)

    def supports_packed_mixed_verify(self) -> bool:
        return (
            not self.is_draft
            and self.step_counter is None
            and self.tree_verify is None
            and not self.is_mxfp8
            and not self.is_fp8
            and self._extend_kernel_capturable(self.head_dim, -1, 0.0, False)
        )

    def pack_mixed_verify(self, counts: torch.Tensor, total_rows: int) -> None:
        """The MIXED round's decode request ``i`` keeps its window's first
        ``counts[i]`` rows (``total_rows`` in all): one cached-KV extend over
        every request serves the round, eager or at a captured shape."""
        if self._live_requests is None:
            raise RuntimeError("pack_mixed_verify before init_forward_metadata")
        self._packed_verify_counts = counts
        self._packed_verify_rows = total_rows
        self.mixed_decode_metadata = None
        self.forward_extend_metadata = self._mixed_request_metadata()
        self._live_extend_metadata = self.forward_extend_metadata

    def _mixed_request_metadata(self) -> MHAExtendMetadata:
        """A MIXED round as one cached-KV extend over every request: each
        prefill request's chunk, then each decode request's window rows (all
        ``spec_num_tokens``, or the kept ones of a packed round), the causal
        suffix of its cache (the prologue has written them)."""
        live = self._live_requests
        if live is None:
            raise RuntimeError("prepare_prefill_metadata before init_forward_metadata")
        bs = live.seq_lens.shape[0]
        num_decodes = bs - live.num_extends
        width = self.spec_num_tokens
        counts = self._packed_verify_counts
        decode_lens = (
            live.seq_lens.new_full((num_decodes,), width)
            if counts is None
            else counts.to(torch.int32)
        )
        query_lens = torch.cat((live.extend_seq_lens.to(torch.int32), decode_lens))
        seq_lens = live.seq_lens
        if counts is not None:
            # The cache a kept row sees ends at its own row.
            seq_lens = torch.cat(
                (
                    seq_lens[: live.num_extends],
                    seq_lens[live.num_extends :] - width + decode_lens,
                )
            )
        # Host lengths: a packed round's per-request split lives on the device,
        # and host readers need only the total and a bound. A split that sums
        # to the kept rows, none past the window, stands in for it.
        query_lens_cpu = [int(x) for x in live.extend_seq_lens_cpu.tolist()]
        if counts is None:
            query_lens_cpu += [width] * num_decodes
        else:
            rows, extra = divmod(self._packed_verify_rows, num_decodes)
            query_lens_cpu += [rows + 1] * extra + [rows] * (num_decodes - extra)
        cu_cpu = [0]
        for length in query_lens_cpu:
            cu_cpu.append(cu_cpu[-1] + length)
        pad = torch.nn.functional.pad
        return MHAExtendMetadata(
            page_table=live.page_table,
            seq_lens=seq_lens,
            extend_seq_lens=query_lens,
            cu_extend_seq_lens=pad(
                torch.cumsum(query_lens, 0, dtype=torch.int32), (1, 0)
            ),
            cu_seqlens_kv=pad(torch.cumsum(seq_lens, 0, dtype=torch.int32), (1, 0)),
            extend_prefix_lens=seq_lens - query_lens,
            extend_seq_lens_cpu=query_lens_cpu,
            cu_extend_seq_lens_cpu=cu_cpu,
            # Decode lengths live only on the device.
            cache_seqlens_cpu=[],
            max_extend_seq_len=max(*query_lens_cpu, width),  # a true bound per request
            max_seqlen_k=self.max_context_len,
            is_mixed=True,
            max_extend_prefix_len=int(live.extend_prefix_lens_cpu.max().item()),
        )

    def _allocate_capacity_extend(
        self, token_capacity: int, bs: int, source: MHAExtendMetadata
    ) -> MHAExtendMetadata:
        def rows(tensor: torch.Tensor, n: int) -> torch.Tensor:
            return tensor.new_zeros((n, *tensor.shape[1:]))

        width = self.spec_num_tokens
        index = torch.zeros(
            bs * width, dtype=torch.int64, device=source.seq_lens.device
        )
        decode_rows = _CapacityDecodeRows(
            page_table=rows(source.page_table, bs),
            seq_lens=rows(source.seq_lens, bs),
            gather=index,
            scatter=index.clone(),
            width=width,
        )
        return MHAExtendMetadata(
            page_table=rows(source.page_table, bs),
            seq_lens=rows(source.seq_lens, bs),
            extend_seq_lens=rows(source.extend_seq_lens, bs),
            cu_extend_seq_lens=rows(source.cu_extend_seq_lens, bs + 1),
            cu_seqlens_kv=rows(source.cu_seqlens_kv, bs + 1),
            extend_prefix_lens=rows(source.extend_prefix_lens, bs),
            extend_seq_lens_cpu=[],
            cu_extend_seq_lens_cpu=[0],
            cache_seqlens_cpu=[],
            max_extend_seq_len=token_capacity,
            # The kernel bounds its key loop by each request's own length;
            # this bound only sizes work, so the context limit serves all.
            max_seqlen_k=self.max_context_len,
            is_mixed=False,
            capacity=True,
            decode_rows=decode_rows,
        )

    def _refresh_capacity_extend(
        self, target: MHAExtendMetadata, source: MHAExtendMetadata
    ) -> None:
        """Copy this forward's live metadata into a shape's storage, in place.

        Unused request slots get no query rows and an empty cache, so the
        captured kernel skips them; the host mirrors describe the live
        requests for host-side readers outside the graph.
        """
        live_bs = source.seq_lens.shape[0]
        for dst, src in (
            (target.page_table, source.page_table),
            (target.seq_lens, source.seq_lens),
            (target.extend_seq_lens, source.extend_seq_lens),
            (target.extend_prefix_lens, source.extend_prefix_lens),
        ):
            dst[:live_bs].copy_(src)
            dst[live_bs:].zero_()
        for dst, src in (
            (target.cu_extend_seq_lens, source.cu_extend_seq_lens),
            (target.cu_seqlens_kv, source.cu_seqlens_kv),
        ):
            dst[: live_bs + 1].copy_(src)
            if dst.shape[0] > live_bs + 1:
                dst[live_bs + 1 :].copy_(
                    src[live_bs:].expand(dst.shape[0] - live_bs - 1)
                )
        target.extend_seq_lens_cpu = source.extend_seq_lens_cpu
        target.cu_extend_seq_lens_cpu = source.cu_extend_seq_lens_cpu
        target.cache_seqlens_cpu = source.cache_seqlens_cpu
        target.max_extend_prefix_len = source.max_extend_prefix_len
        target.plan_cache = {}

    @property
    def prefill_metadata_is_capture_ready(self) -> bool:
        metadata = self.forward_extend_metadata
        # A MIXED round's capacity metadata covers its decode windows too.
        return metadata is not None and metadata.capacity

    def runs_attention_inline(self, layer: PagedAttention, *, sinks: bool) -> bool:
        return (
            self.prefill_metadata_is_capture_ready
            and self._extend_kernel_capturable(
                int(layer.qk_head_dim),
                int(layer.sliding_window_size),
                float(layer.logit_cap),
                sinks,
            )
        )

    def _decode_views(self, bs: int) -> MHADecodeMetadata:
        """Per-bs decode metadata views over the persistent buffers: one
        builder for capture and refresh, cached per bs — pointer-stable."""
        metadata = self._decode_views_by_bs.get(bs)
        if metadata is None:
            expanded_bs = bs * self.block_decode_expansion
            metadata = MHADecodeMetadata(
                page_table=self.page_table_buf[:expanded_bs],
                seq_lens=self.seq_lens_buf[:expanded_bs],
            )
            self._decode_views_by_bs[bs] = metadata
        return metadata

    def refresh_decode_metadata(
        self,
        bs: int,
        actual_bs: int,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        *,
        num_extends: int = 0,
        for_graph_replay: bool = False,
    ) -> None:
        del num_extends
        if self.block_decode_active:
            # DFLASH draft: replicate each request's page table to its
            # spec_num_tokens block positions. Under replay the block-end
            # seq_lens are re-derived inside the captured graph
            # (fill_block_decode_seq_lens); eager has no in-graph writer, and
            # the capture seeding needs the same safe baseline.
            spec = self.spec_num_tokens
            self.page_table_buf[: bs * spec].view(bs, spec, self.max_num_pages).copy_(
                page_table[:bs, None, :]
            )
            if not for_graph_replay or actual_bs == 0:
                self.fill_block_decode_seq_lens(bs, seq_lens)
        else:
            # Clamp short requests (padded requests replay at seq_len 1) to
            # the verify floor: verify derives per-token lengths as
            # seq - N + t + 1, which must stay positive. Plain decode and
            # drafts have floor 1 (identity).
            torch.clamp_min(
                seq_lens[:bs], self.verify_floor, out=self.seq_lens_buf[:bs]
            )
            self._refresh_tree_prefix(bs, self.seq_lens_buf)
            self.page_table_buf[:bs].copy_(page_table[:bs])
        self.forward_decode_metadata = self._decode_views(bs)
        self._schedule_stale = True

    def decode_buffer_targets(
        self, bs: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.block_decode_active:
            return None
        return self.seq_lens_buf[:bs], self.page_table_buf[:bs]

    @property
    def decode_seq_lens_floor(self) -> int:
        return self.verify_floor

    def publish_decode_metadata(
        self, bs: int, seq_lens: torch.Tensor, *, num_extends: int
    ) -> None:
        del seq_lens, num_extends
        # The router filled seq_lens_buf (floored) through decode_buffer_targets.
        self._refresh_tree_prefix(bs, self.seq_lens_buf)
        self.forward_decode_metadata = self._decode_views(bs)
        self._schedule_stale = True

    def _decode_schedule(
        self,
        layer: PagedAttention,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens: torch.Tensor,
        max_seqlen_q: int,
        sinks: torch.Tensor | None,
        scale_kwargs: dict,
    ) -> torch.Tensor | None:
        """The split schedule this layer's decode call reads, or None for
        the kernel's default split. Only the target's full-attention layers
        of the leaf's own shape read it; drafts keep the default, as their
        in-round length updates rebuild no metadata."""
        if self.is_draft or layer.sliding_window_size >= 0:
            return None
        key = (layer.layer_id, max_seqlen_q)
        reads = self._layer_reads_schedule.get(key)
        if reads is None:
            reads = (
                q.shape[1] == self.tp_q_head_num
                and k_cache.shape[2] == self.tp_kv_head_num
                and max_seqlen_q == self.verify_floor
                and mha_decode_takes_schedule(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    max_seqlen_q=max_seqlen_q,
                    logit_cap=layer.logit_cap,
                    sinks=sinks,
                    solution=self.kernel_solution,
                    **scale_kwargs,
                )
            )
            self._layer_reads_schedule[key] = reads
        if not reads:
            return None
        if self._schedule_stale:
            computed = mha_decode_schedule(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                cache_seqlens=cache_seqlens,
                max_seqlen_q=max_seqlen_q,
                logit_cap=layer.logit_cap,
                sinks=sinks,
                out=self.decode_schedule_buf,
                solution=self.kernel_solution,
                **scale_kwargs,
            )
            if computed is None:
                # No schedule kernel serves these calls. Its selection can
                # differ from the decode kernel's, for example under an
                # override. These calls keep the default split rather than
                # read an unset schedule.
                self._layer_reads_schedule[key] = False
                return None
            self._schedule_stale = False
        return self.decode_schedule_buf

    def _plan_for_layer(self, layer: PagedAttention, sinks) -> dict:
        """Plan extend_mode using this layer's qk_head_dim (F3c).

        Backend ``self.head_dim`` is the model default (often 256). Gemma-4
        global layers use 512; planning with the layer dim lets sm90 pick
        ``prewrite`` so those layers hit paged FA2 extend instead of Triton
        ragged prefill.
        """
        head_dim = int(layer.qk_head_dim)
        key = (
            head_dim,
            int(layer.sliding_window_size),
            float(layer.logit_cap),
            sinks is not None,
        )
        cached = self._plan_by_head_dim.get(key)
        if cached is None:
            cached = mha_plan(
                dtype=self._plan_dtype,
                head_dim=head_dim,
                window_left=layer.sliding_window_size,
                logit_cap=layer.logit_cap,
                sinks=sinks,
                return_lse=False,
                solution=self.kernel_solution,
            )
            self._plan_by_head_dim[key] = cached
        return cached

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: PagedAttention,
        out_cache_loc: torch.Tensor,
        token_to_kv_pool,
        bs: int,
        **kwargs,
    ) -> torch.Tensor:
        assert layer.qk_head_dim == layer.v_head_dim

        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        metadata = self.forward_decode_metadata
        max_seqlen_q = q.shape[0] // metadata.seq_lens.shape[0]
        tree = self._tree_lane_rows(bs) or self._tree_verify_rows(
            bs, max_seqlen_q, metadata.page_table, metadata.seq_lens
        )
        if tree is not None:
            return self._tree_cascade(
                q, layer, token_to_kv_pool, tree, sinks=kwargs.get("sinks")
            )
        return self._decode_rows(
            q,
            layer,
            token_to_kv_pool,
            metadata,
            kwargs.get("sinks"),
        )

    def _decode_rows(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        metadata: MHADecodeMetadata,
        sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        scale_kwargs = {}
        if self.is_mxfp8:
            q, q_sf = self._quantize_mxfp8_tokens(q)
            k_sf, v_sf = token_to_kv_pool.get_kv_scale_buffer(layer.layer_id)
            scale_kwargs = dict(q_scale=q_sf, k_scale=k_sf, v_scale=v_sf)
        elif self.is_fp8 and self.cast_query_to_fp8:
            # A no-op on the prologue's decode query (see query_dtype).
            q = q.to(self.kv_cache_dtype)
            scale_kwargs = _fp8_scale_kwargs(layer)

        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        max_seqlen_q = q.shape[0] // metadata.seq_lens.shape[0]
        schedule = self._decode_schedule(
            layer,
            q,
            k_cache,
            v_cache,
            metadata.seq_lens,
            max_seqlen_q,
            sinks,
            scale_kwargs,
        )
        output = mha_decode_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.page_table,
            cache_seqlens=metadata.seq_lens,
            window_left=layer.sliding_window_size,
            window_sink=layer.sliding_window_sink,
            logit_cap=layer.logit_cap,
            softmax_scale=layer.scaling,
            sinks=sinks,
            max_seqlen_k=self.max_context_len,
            max_seqlen_q=max_seqlen_q,
            schedule=schedule,
            solution=self.kernel_solution,
            **scale_kwargs,
        )
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def tree_support(self) -> TreeSupport:
        if self.kv_cache_dtype == self.qkv_dtype:
            return TreeSupport(verify_blocker=None, draft_blocker=None)
        name = type(self).__name__
        return TreeSupport(
            verify_blocker=f"{name} reads the verify window K/V in the model dtype; "
            f"kv_cache_dtype {self.kv_cache_dtype} is not supported",
            draft_blocker=f"{name} reads the lane window K/V in the model dtype; "
            f"kv_cache_dtype {self.kv_cache_dtype} is not supported",
        )

    def _tree_cascade(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        tree: TreeCascadeRows,
        *,
        sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        """Draft-tree attention (verify nodes or drafting lanes): a causal
        ``rows``-token pass over the committed prefix with its log-sum-exp,
        then the tree window and the prefix tail merged into it
        (``tree_window_attention``); the trtllm leaf's cascade with a portable
        prefix half.

        A sliding-window draft layer sees the window frozen at the round's
        prefix end: each lane decodes the prefix alone (its query placed at the
        prefix's last key), so no prefix tail remains for the window kernel.
        """
        causal_prefix = layer.sliding_window_size < 0
        # Only lane rows (their own tables) decode a sliding window.
        if sinks is not None or (not causal_prefix and tree.row_page_table is None):
            raise NotImplementedError(
                "draft trees have no sliding-window or attention-sink path yet"
            )
        if layer.logit_cap:
            raise NotImplementedError("draft trees have no logit-cap path yet")
        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        if causal_prefix:
            # Pinned to Triton, bypassing selection: its causal mask keeps row r
            # at key P - R + r even when the prefix P is shorter than the R rows
            # (the partial then covers fewer keys, or none), which the window
            # kernel's merge assumes. Its decode folds a request's rows into one
            # pass over the prefix, which every row shares.
            prefix_out, prefix_lse = mha_decode_with_kvcache(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=tree.page_table,
                cache_seqlens=tree.prefix_lens,
                max_seqlen_k=self.max_context_len,
                max_seqlen_q=tree.rows,
                window_left=-1,
                logit_cap=0.0,
                sinks=None,
                return_lse=True,
                softmax_scale=layer.scaling,
                solution="triton",
            )
        else:
            prefix_out, prefix_lse = self._lane_prefix_decode(
                q, layer, k_cache, v_cache, tree
            )
        dim = layer.qk_head_dim
        out = tree_window_attention(
            q,
            k_cache.view(-1, layer.tp_k_head_num, dim),
            v_cache.view(-1, layer.tp_v_head_num, dim),
            tree.page_table,
            tree.seq_lens,
            tree.mask,
            prefix_out,
            # The window kernel merges in base 2.
            prefix_lse * 1.4426950408889634,
            rows_per_req=tree.rows,
            window=tree.window,
            causal_prefix=causal_prefix,
            page_size=self.kernel_page_size,
            sm_scale=layer.scaling,
        )
        return out.view(-1, layer.tp_q_head_num * dim)

    def _lane_prefix_decode(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        tree: TreeCascadeRows,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The drafting lanes' sliding-window prefix partial. Every lane of a
        request queries the same keys (the window ending at the request's
        prefix end), so the lanes ride as extra query heads of one decode per
        request: head ``h * rows + r`` is lane ``r``'s head ``h``, a grouped
        query of KV head ``h``, and each request's keys are read once instead
        of once per lane."""
        rows = tree.rows
        num_reqs = q.shape[0] // rows
        heads, dim = q.shape[1], q.shape[2]
        folded = q.view(num_reqs, rows, heads, dim).transpose(1, 2)
        # Pinned to Triton, bypassing selection: its folded decode returns the
        # log-sum-exp the window kernel merges with, and one program per KV
        # head and key split serves every lane's grouped heads.
        out, lse = mha_decode_with_kvcache(
            q=folded.reshape(num_reqs, heads * rows, dim),
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=tree.page_table,
            cache_seqlens=tree.prefix_lens,
            max_seqlen_k=self.max_context_len,
            max_seqlen_q=1,
            window_left=layer.sliding_window_size,
            return_lse=True,
            softmax_scale=layer.scaling,
            solution="triton",
        )
        out = out.view(num_reqs, heads, rows, -1).transpose(1, 2)
        lse = lse.view(num_reqs, heads, rows).transpose(1, 2)
        return out.reshape(q.shape[0], heads, -1), lse.reshape(q.shape[0], heads)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        out_cache_loc: torch.Tensor,
        token_to_kv_pool,
        bs: int,
        **kwargs,
    ) -> torch.Tensor:
        assert layer.qk_head_dim == layer.v_head_dim
        assert k is not None and v is not None

        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        v = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)

        metadata = self.forward_extend_metadata
        sinks = kwargs.get("sinks")
        if metadata.capacity:
            if self.runs_attention_inline(layer, sinks=sinks is not None):
                return self._forward_extend_capacity(
                    q, layer, token_to_kv_pool, metadata, sinks
                )
            # A layer whose extend kernel is not capturable (another head
            # dim, a sliding window, a logit cap or sinks than the shape was
            # admitted for) breaks: it runs eagerly over the live metadata.
            metadata = self._live_extend_metadata
        decode = self.mixed_decode_metadata
        if decode is not None:
            # MIXED: extend tokens first, then each decode request's
            # spec_num_tokens rows (one without speculation, the verify
            # window with it), attended causally over the request's cache.
            num_extend_tokens = metadata.cu_extend_seq_lens_cpu[-1]
            num_decode = decode.seq_lens.shape[0] * self.spec_num_tokens
            extend_out = self._extend_rows(
                q[:num_extend_tokens],
                k[:num_extend_tokens],
                v[:num_extend_tokens],
                layer,
                token_to_kv_pool,
                metadata,
                sinks,
            )
            decode_out = self._decode_rows(
                q[num_extend_tokens : num_extend_tokens + num_decode],
                layer,
                token_to_kv_pool,
                decode,
                sinks,
            )
            return torch.cat((extend_out, decode_out))
        return self._extend_rows(q, k, v, layer, token_to_kv_pool, metadata, sinks)

    def _extend_rows(self, q, k, v, layer, token_to_kv_pool, metadata, sinks):
        plan = self._plan_for_layer(layer, sinks)
        extend_mode = plan.get("extend_mode", "prewrite")
        if (
            not metadata.is_mixed
            and metadata.max_extend_prefix_len == 0
            and extend_mode == "postwrite"
        ):
            if is_warming_up():
                # Startup warms kernels with a fresh prefill, which skips the
                # cached-prefix kernel a later prefix-cache hit runs. Run that
                # too, on the same rows, so it compiles its variants now; its
                # output is not used.
                self._forward_extend(q, layer, token_to_kv_pool, metadata, sinks)
            return self._forward_prefill(q, k, v, layer, metadata, sinks)
        return self._forward_extend(q, layer, token_to_kv_pool, metadata, sinks)

    def _forward_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        metadata: MHAExtendMetadata,
        sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        q, k, v = _slice_extend_inputs(metadata, q, k, v)
        output = mha_prefill(
            q=q,
            k=k,
            v=v,
            cu_seqlens=metadata.cu_extend_seq_lens,
            cu_seqlens_cpu=metadata.cu_extend_seq_lens_cpu,
            max_seqlen=metadata.max_extend_seq_len,
            window_left=layer.sliding_window_size,
            logit_cap=layer.logit_cap,
            softmax_scale=layer.scaling,
            sinks=sinks,
            skip_softmax_threshold=self.skip_softmax_threshold,
            solution=self.kernel_solution,
        )
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def _forward_extend_capacity(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        metadata: MHAExtendMetadata,
        sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        """A captured shape's extend: one cached-KV kernel over every row the
        forward carries, read through the shape's fixed-address metadata.

        No host value of this forward enters the launch: the prologue already
        wrote the new K/V, every bound is on the device, and the grid comes
        from the token capacity. Rows past the live tokens belong to no
        request; they come back zero, as an eager break's handoff leaves
        them.
        """
        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        output = mha_extend_with_kvcache(
            q=q,
            cu_seqlens_q=metadata.cu_extend_seq_lens,
            cu_seqlens_kv=metadata.cu_seqlens_kv,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.page_table,
            cache_seqlens=metadata.seq_lens,
            max_seqlen_q=metadata.max_extend_seq_len,
            max_seqlen_k=metadata.max_seqlen_k,
            is_causal=True,
            window_left=layer.sliding_window_size,
            logit_cap=layer.logit_cap,
            softmax_scale=layer.scaling,
            sinks=sinks,
            solution=self.kernel_solution,
        )
        rows = torch.arange(output.shape[0], device=output.device)
        live = (rows < metadata.cu_extend_seq_lens[-1])[:, None, None]
        output = torch.where(live, output, output.new_zeros(()))
        decode = metadata.decode_rows
        if decode is not None:
            # The decode windows: the decode kernel at the full window width
            # (a GQA group shares each key load, unlike the extend tiles),
            # written back to the rows the forward kept.
            windows = mha_decode_with_kvcache(
                q=q.index_select(0, decode.gather),
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=decode.page_table,
                cache_seqlens=decode.seq_lens,
                window_left=layer.sliding_window_size,
                window_sink=layer.sliding_window_sink,
                logit_cap=layer.logit_cap,
                softmax_scale=layer.scaling,
                sinks=sinks,
                max_seqlen_k=self.max_context_len,
                max_seqlen_q=decode.width,
                schedule=None,
                solution=self.kernel_solution,
            )
            with_trash = torch.cat((output, output.new_zeros((1, *output.shape[1:]))))
            with_trash.index_copy_(
                0, decode.scatter, windows.view(-1, *output.shape[1:])
            )
            output = with_trash[:-1]
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def _forward_extend(
        self,
        q: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        metadata: MHAExtendMetadata,
        sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        (q,) = _slice_extend_inputs(metadata, q)

        scale_kwargs = {}
        if self.is_mxfp8:
            q, q_sf = self._quantize_mxfp8_tokens(q)
            k_sf, v_sf = token_to_kv_pool.get_kv_scale_buffer(layer.layer_id)
            scale_kwargs = dict(q_scale=q_sf, k_scale=k_sf, v_scale=v_sf)
        elif self.is_fp8 and self.cast_query_to_fp8:
            q = q.to(self.kv_cache_dtype)
            scale_kwargs = _fp8_scale_kwargs(layer)

        k_cache, v_cache = self._get_kv_cache(layer, token_to_kv_pool)
        output = mha_extend_with_kvcache(
            q=q,
            cu_seqlens_q=metadata.cu_extend_seq_lens,
            cu_seqlens_kv=metadata.cu_seqlens_kv,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.page_table,
            cache_seqlens=metadata.seq_lens,
            max_seqlen_q=metadata.max_extend_seq_len,
            max_seqlen_k=metadata.max_seqlen_k,
            is_causal=True,
            window_left=layer.sliding_window_size,
            logit_cap=layer.logit_cap,
            softmax_scale=layer.scaling,
            sinks=sinks,
            solution=self.kernel_solution,
            host_meta={
                "cu_seqlens_q_cpu": metadata.cu_extend_seq_lens_cpu,
                "cache_seqlens_cpu": metadata.cache_seqlens_cpu,
                "plan_cache": metadata.plan_cache,
            },
            **scale_kwargs,
        )
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    # ------------------------------------------------------------------
    # MXFP8 helpers
    # ------------------------------------------------------------------

    def _quantize_mxfp8_tokens(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token MXFP8: (fp8-e4m3 [T, H, D], UE8M0 scales [T, H, D // 32]).

        Accepts query rows as [T, H, D] or [T, H * D].
        """
        t, d = x.shape[0], self.head_dim
        h = x.numel() // (t * d)
        # (A PDL triton variant measured 0.07 ms slower e2e at decode Q shapes; flashinfer stays)
        data, sf = quantize_mxfp8(x.reshape(t * h, d))
        return (
            data.view(t, h, d),
            sf.view(torch.float8_e8m0fnu).view(t, h, d // 32),
        )

    def _get_kv_cache(self, layer: PagedAttention, token_to_kv_pool):
        # Page ids are in this leaf's kernel-page units (the router expanded
        # them), so view the cache at that size.
        k_raw = token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_raw = token_to_kv_pool.get_value_buffer(layer.layer_id)
        if k_raw.ndim == 4:
            if k_raw.shape[1] != self.kernel_page_size:
                raise ValueError("strided MHA pages must match the kernel page size")
            return k_raw, v_raw
        k_cache = k_raw.view(
            -1,
            self.kernel_page_size,
            layer.tp_k_head_num,
            layer.qk_head_dim,
        )
        v_cache = v_raw.view(
            -1,
            self.kernel_page_size,
            layer.tp_v_head_num,
            layer.v_head_dim,
        )
        return k_cache, v_cache


for _backend_name in _KERNEL_SOLUTION_BY_BACKEND:
    register_backend(_backend_name, {AttentionArch.MHA}, MHAAttnBackend)
