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

"""Bounded packed CSA2 scoring and DeepSelect through existing TS integrations."""

from functools import lru_cache

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.ops.attention.dsv4.deep_gemm import (
    _mxfp4_cache_view,
    warmup_mqa_logits,
)
from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.indexer import (
    _sparse_candidate_logits,
    _sparse_candidate_scores,
    _sparse_geometry,
    clean_logits_and_block_max,
    gather_index_pages,
)
from tokenspeed_kernel.ops.attention.dsv41._inputs import IndexQueryInput
from tokenspeed_kernel.ops.attention.dsv41._metadata import (
    IndexGeometry,
    index_logit_rows,
)
from tokenspeed_kernel.ops.attention.dsv41._triton.rope import (
    triton_dsv41_index_query_rope_quant,
)
from tokenspeed_kernel.ops.attention.dsv41.cute_dsl import (
    sparse_index_scores,
    sparse_index_scores_supported,
)
from tokenspeed_kernel.ops.attention.dsv41.deep_select import (
    _candidate_picks,
    _native_indices,
    _prepared_picks,
    _topk_picks,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import (
    _LAYOUTS,
    _finish_topk,
    _index_topk_outputs,
    block_maxima_with_lengths,
    candidate_scores,
    clean_block_maxima,
    clean_logits,
    clean_logits_for_selection,
    dense_ranges,
    finish_write_selection,
    mask_invalid_pages,
    mask_invalid_table_pages,
    masked_candidate_scores,
    pack_index_inputs,
    quantize_index_queries,
    safe_metadata,
)
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
    prepare_cuda_toolkit_env,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.deep_select import deep_select_alignment
from tokenspeed_kernel.thirdparty.deepgemm import (
    SM120_ARCH_MAJOR,
    deepgemm_supports_sm120,
)

platform = current_platform()

# Workstation Blackwell (SM120) scores both index row formats with DeepGEMM: the
# FP8 ``index_v4`` rows with the FP8 MQA kernels (as Hopper does), and the packed
# 68-byte V4.1 rows (MXFP4 values plus a UE8M0 word) with the block-scaled paged,
# contiguous and sparse MQA kernels. The upstream DeepSelect package ships sm100
# cubins only; the in-tree CuTe DSL selector runs there in its compact
# shared-memory profile.
_SM120_BUILD = platform.is_hopper_plus and deepgemm_supports_sm120()
_SM120_FP8_INDEXER = _SM120_BUILD and platform.arch_version.major == SM120_ARCH_MAJOR
_FP8_INDEXER = platform.is_hopper or _SM120_FP8_INDEXER

if platform.is_blackwell and has_optional_package("deep_gemm"):
    prepare_cuda_toolkit_env()
    import deep_gemm

if _FP8_INDEXER:
    prepare_cuda_toolkit_env()
    if has_optional_package("deep_gemm"):
        import deep_gemm

    # The selector compiles with nvidia-cutlass-dsl, a CUDA-only dependency.
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl import deep_select as row_select


@lru_cache(maxsize=1)
def is_native_indexer_available() -> bool:
    """Whether sm100 packed DeepGEMM MQA scoring (with upstream DeepSelect) runs here."""
    return platform.is_blackwell and has_optional_package("deep_gemm")


def is_packed_sm120_indexer_available() -> bool:
    """Whether SM120 scores packed 68-byte V4.1 index rows with DeepGEMM."""
    return _SM120_FP8_INDEXER


@lru_cache(maxsize=32)
def _warmup_indexer(heads: int, device: torch.device, enable_pdl: bool) -> None:
    """Compile packed MQA kernels before capture; retain no tensors."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up packed indexer kernels before graph capture")
    deep_gemm.set_pdl(enable_pdl)
    warmup_mqa_logits(
        num_heads=heads,
        index_head_dim=128,
        cache_block_size=64,
        max_decode_tokens=32,
        device=device,
        logits_dtype=torch.bfloat16,
    )


def _api_for(heads, device):
    enabled = pdl_enabled()
    _warmup_indexer(heads, device, enabled)
    if deep_gemm.get_pdl() != enabled:
        deep_gemm.set_pdl(enabled)
    return deep_gemm


def _api(queries):
    return _api_for(queries[0].shape[1], queries[0].device)


def _padded_rows(logits, alignment):
    """View DeepGEMM's rows at the cleaned copy's padded width when they hold it.

    The cleaned copy is ``alignment``-element padded; DeepGEMM pads each row
    further (to 1024 bytes). Columns past the logits are never read: consumers
    stop at each row's end, which is within the logits.
    """
    rows, columns = logits.shape
    width = (columns + alignment - 1) // alignment * alignment
    needed = logits.storage_offset() + (rows - 1) * logits.stride(0) + width
    if (
        width == columns
        or width > logits.stride(0)
        or needed * logits.element_size() > logits.untyped_storage().nbytes()
    ):
        return logits
    return logits.as_strided((rows, width), (logits.stride(0), 1))


def _paged_geometry(
    api,
    cache,
    block_table,
    valid_lengths,
    capacity,
    page_size,
    index_metadata,
    tile_begin,
    tile_end,
):
    """Sanitized table, lengths, context lengths, schedule and request ids of a tile.

    Built once per index_metadata for each (tile, page count, capacity, page
    size, SM count) and reused by later calls, also from other streams;
    prepare_index_topk builds it ahead with the same arguments.
    """
    # Native TMA loads have no page upper-bound mask. Sanitize a scratch table
    # before launching, leaving the scheduler's LCM tables unchanged.
    key = (tile_begin, tile_end, cache.shape[0], capacity, page_size, api.get_num_sms())
    geometry = index_metadata.paged.get(key) if index_metadata is not None else None
    if geometry is not None:
        return geometry.acquire()
    table, lengths = safe_metadata(
        block_table, valid_lengths, cache.shape[0], capacity, page_size
    )
    context_lens = lengths[:, None]
    request_indices = (
        index_metadata.source.acquire()[2] if index_metadata is not None else None
    )
    if request_indices is None:
        # Blackwell schedules one query row per request entry: without a
        # grouping every row is its own request.
        indices = torch.arange(lengths.numel(), device=cache.device, dtype=torch.int32)
    else:
        # Padding must not end an active request's run with a zero length:
        # the native scheduler sizes shared KV work from the run's last row.
        padding_start = torch.iinfo(torch.int32).min
        indices = torch.where(
            lengths > 0,
            request_indices[tile_begin:tile_end],
            torch.arange(
                padding_start,
                padding_start + lengths.numel(),
                device=cache.device,
                dtype=torch.int32,
            ),
        )
    schedule = api.get_paged_mqa_logits_metadata(
        context_lens, page_size, api.get_num_sms(), indices=indices
    )
    if index_metadata is not None:
        index_metadata.paged[key] = IndexGeometry(
            (table, lengths, context_lens, schedule, indices)
        )
    return table, lengths, context_lens, schedule, indices


def _paged_scores(
    queries,
    cache,
    weights,
    block_table,
    valid_lengths,
    capacity,
    page_size,
    index_metadata,
    tile_begin,
    tile_end,
    prepare_blocks,
):
    if cache.stride(0) >= 2**31 or cache.stride(0) % 16 or cache.data_ptr() % 16:
        raise ValueError(
            "DeepGEMM packed pages require aligned sub-2GiB strides; use the portable solution"
        )
    if queries[0].shape[0] == 0:
        return (
            torch.zeros((0, capacity), dtype=torch.bfloat16, device=cache.device),
            valid_lengths,
            None,
        )
    api = _api(queries)
    table, lengths, context_lens, schedule, indices = _paged_geometry(
        api,
        cache,
        block_table,
        valid_lengths,
        capacity,
        page_size,
        index_metadata,
        tile_begin,
        tile_end,
    )
    logits = api.fp8_fp4_paged_mqa_logits(
        q=(
            queries[0].contiguous().view(torch.int8).unsqueeze(1),
            queries[1].contiguous().unsqueeze(1),
        ),
        kv_cache=_mxfp4_cache_view(cache, page_size),
        weights=weights.float().contiguous(),
        context_lens=context_lens,
        block_table=table,
        schedule_meta=schedule,
        max_context_len=capacity,
        logits_dtype=torch.bfloat16,
        indices=indices,
    )
    if prepare_blocks:
        input_alignment, _ = deep_select_alignment()
        cleaned, block_scores, block_ends = clean_logits_and_block_max(
            logits,
            lengths,
            block_table,
            cache.shape[0],
            capacity,
            page_size,
            input_alignment,
        )
        return cleaned, lengths, (block_scores, block_ends)
    input_alignment = deep_select_alignment()[0]
    alignment = input_alignment // logits.element_size()
    if logits.stride(0) * logits.element_size() % input_alignment == 0:
        # DeepSelect borrows rows whose stride meets its alignment and reads
        # [0, end); the block and candidate gathers mask at end too. Native
        # rows are unspecified past the context, as the cleaned copy is past
        # its last live tile, so only holes before end need -inf.
        mask_invalid_table_pages(
            logits, lengths, block_table, cache.shape[0], page_size
        )
        return _padded_rows(logits, alignment), lengths, None
    return (
        clean_logits_for_selection(
            logits,
            lengths,
            block_table,
            cache.shape[0],
            capacity,
            page_size,
            alignment,
        ),
        lengths,
        None,
    )


def _pack_index_keys(cache, page_table, history_rows):
    """Gather each request history once into one packed key buffer.

    history_rows gives the consecutive query rows sharing one history. Returns
    (keys, scales) for all histories back to back, the flattened history page
    list they came from, and each row's int32 start.
    Host ints only drive slicing and fills, so no host-device copy or sync.
    """
    page_size = 64
    span = page_table.shape[1] * page_size
    starts = torch.empty(
        page_table.shape[0], dtype=torch.int32, device=page_table.device
    )
    rows = []
    first = 0
    for run, count in enumerate(history_rows):
        rows.append(page_table[first : first + 1])
        starts[first : first + count].fill_(run * span)
        first += count
    pages = rows[0][0] if len(rows) == 1 else torch.cat(rows).reshape(-1)
    return gather_index_pages(cache, pages, page_size), pages, starts


def _dense_scores(
    queries,
    keys,
    weights,
    lengths,
    pages,
    capacity,
    offsets,
    history_pages,
):
    api = _api(queries)
    starts, packed_ends = dense_ranges(lengths, capacity, offsets)
    logits = api.fp8_fp4_mqa_logits(
        q=(queries[0].view(torch.int8), queries[1]),
        kv=(keys[0].view(torch.int8), keys[1]),
        weights=weights,
        cu_seq_len_k_start=starts,
        cu_seq_len_k_end=packed_ends,
        max_seqlen_k=capacity,
        logits_dtype=torch.bfloat16,
    )
    visible = lengths.clamp(0, capacity).to(torch.int32)
    # DeepSelect reads only [0, end); mask holes there without copying logits.
    return mask_invalid_pages(logits, visible, history_pages, offsets, pages, 64)


@register_kernel(
    "attention",
    "dsv41_index_topk",
    name="deep_gemm_dsv41_index_topk",
    solution="deep_gemm",
    signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
    # Fuses RoPE and query quantization when index_q is an IndexQueryInput,
    # and resolves the selection's SelectionSlots in its finishing kernel.
    traits={
        "native_indexer": frozenset({True}),
        "supports_index_query_input": frozenset({True}),
        "supports_selection_slots": frozenset({True}),
    },
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 3),
        vendors=frozenset({"nvidia"}),
    ),
    priority=Priority.SPECIALIZED,
)
def index_topk(
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
    index_metadata,
    slots,
):
    """Score bounded query tiles; cache and selections remain caller owned.

    slots is a SelectionSlots for every query row, or None.
    """
    if process_group is not None or candidate_block_size != 8:
        raise ValueError(
            "Native CSA2 selection requires replicated heads and 8-row blocks"
        )
    query_values = index_q.values if isinstance(index_q, IndexQueryInput) else index_q
    out = _index_topk_outputs(
        query_values,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
    )
    n = query_values.shape[0]
    rows, lengths, blocks, block_lengths = out
    capacity = page_table.shape[1] * 64
    if capacity == 0:
        rows.fill_(-1)
        lengths.zero_()
        blocks.fill_(-1)
        block_lengths.zero_()
        if slots is not None:
            slots.out.fill_(-1)
        return out
    # The caller bounds this call. Dense Full packs one or more request
    # histories; DeepSelect reads [0, end) of the MQA view without a cleaned copy.
    sparse = _use_sparse_candidate_scores(
        index_cache, candidate_blocks, candidate_topk, 512
    )
    # Prefill callers declare which rows share a history (new_index_metadata
    # history_rows); those gather each history once and score densely.
    # Without that declaration (decode/verify) every row scores paged.
    history_rows = None if index_metadata is None else index_metadata.history_rows
    dense = not sparse and history_rows is not None
    # Dense selects block candidates from the MQA logits in place, keeping one
    # score matrix inside the index_logit_rows budget; paged prepares a copy.
    prepare_blocks = candidate_topk > 0 and capacity <= 65536 and not dense
    # The runtime splits dense prefill windows within index_logit_rows using
    # this table width; scoring only checks the budget and never re-splits.
    tile = max(1, query_chunk_size)
    if dense and min(n, tile) > index_logit_rows(capacity):
        raise ValueError(
            f"Dense index scoring of {min(n, tile)} rows x {capacity} columns "
            "exceeds TOKENSPEED_PREFILL_INDEX_LOGITS_MB; split the window"
        )
    cache = index_cache.as_strided(
        (index_cache.shape[0], 64 * 68), (index_cache.stride(0), 1)
    )
    weight_dtype = torch.bfloat16 if sparse else torch.float32
    if isinstance(index_q, IndexQueryInput):
        queries, weights = triton_dsv41_index_query_rope_quant(
            index_q.values,
            weights,
            index_q.positions,
            index_q.cos_sin_cache,
            index_q.weight_scale,
            weight_dtype,
        )
    else:
        queries, weights = pack_index_inputs(index_q, weights, weight_dtype)
    keys = None
    history_pages = None
    key_offsets = None
    if dense:
        keys, history_pages, key_offsets = _pack_index_keys(
            cache, page_table, history_rows
        )
    for begin in range(0, n, tile):
        end = min(begin + tile, n)
        visible = visible_lens[begin:end]
        packed = (queries[0][begin:end], queries[1][begin:end])
        candidates = None if candidate_blocks is None else candidate_blocks[begin:end]
        tile_slots = None if slots is None else slots[begin:end]
        if sparse:
            # Each tile's picks finish straight into out (and slots) in one
            # kernel, which folds in the candidate mask: it takes a pool that
            # fits topk (left unscored) whole, and every consumer reads only
            # [0, end) of a scored row.
            logits, ends, normalized = _sparse_candidate_logits(
                packed,
                weights[begin:end],
                cache,
                page_table[begin:end],
                visible,
                candidates,
                _api(packed),
                skip_score_topk=topk,
                score_alignment=deep_select_alignment()[0] // 2,
                index_metadata=index_metadata,
            )
            indices = _native_indices(logits, ends, topk)
            finish_write_selection(
                (indices, logits, ends, normalized, capacity, 8),
                None,
                tuple(tensor[begin:end] for tensor in out),
                tile_slots,
                True,
            )
            continue
        if dense:
            visible = visible.clamp(0, capacity).to(torch.int32)
            logits = _dense_scores(
                packed,
                keys,
                weights[begin:end],
                visible,
                index_cache.shape[0],
                capacity,
                key_offsets[begin:end],
                history_pages,
            )
            prepared_blocks = None
        else:
            logits, visible, prepared_blocks = _paged_scores(
                packed,
                cache,
                weights[begin:end],
                page_table[begin:end],
                visible,
                capacity,
                64,
                index_metadata,
                begin,
                end,
                prepare_blocks,
            )
        _finish_tile(
            logits,
            visible,
            candidates,
            topk,
            candidate_topk,
            prepared_blocks,
            tuple(tensor[begin:end] for tensor in out),
            tile_slots,
        )
    return out


def _finish_tile(
    logits, visible, candidates, topk, candidate_topk, prepared_blocks, out, slots
):
    """Select a paged or dense tile and finish it in one launch.

    Runs the DeepSelect launches of _select_topk_prepared / select_topk and,
    for a candidate source, select_candidates or the prepared block picks, in
    the same order, then one finish_write_selection for the rows, the pool
    and the requested slots instead of their finish, write and slot passes.
    """
    if candidates is None:
        row_picks = _prepared_picks(logits, visible, topk)
        block_size = 1
    else:
        row_picks = _topk_picks(logits, visible, candidates, topk, 8)
        block_size = 8
    if row_picks is None:
        # Nothing is selectable: a score row without columns (then no block
        # is either) or a Reindex pool without blocks (which sources none).
        # Store what writing finish_selection's all -1 picks stores.
        rows, lengths, blocks, block_lengths = out
        rows.fill_(-1)
        lengths.zero_()
        blocks.fill_(-1)
        block_lengths.zero_()
        if slots is not None:
            slots.out.fill_(-1)
        return
    pool_picks = None
    if candidate_topk and prepared_blocks is None:
        pool_picks = _candidate_picks(logits, visible, candidate_topk, 8)
    elif prepared_blocks is not None:
        block_scores, block_ends = prepared_blocks
        pool_picks = (
            _native_indices(block_scores, block_ends, candidate_topk),
            block_scores,
            block_ends,
        )
    if candidate_topk and pool_picks is None:
        # No block is selectable (a score row without columns): an all -1
        # pool, whose counts the kernel zeroes as for a pass without one.
        out[2].fill_(-1)
        out = (out[0], out[1], out[2][:, :0], out[3])
    finish_write_selection(
        (*row_picks, logits.shape[1], block_size),
        pool_picks,
        out,
        slots,
        False,
    )


@register_kernel(
    "attention",
    "dsv41_index_topk_prepare",
    name="deep_gemm_dsv41_index_topk_prepare",
    solution="deep_gemm",
    signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
    traits={"native_indexer": frozenset({True})},
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 3),
        vendors=frozenset({"nvidia"}),
    ),
    priority=Priority.SPECIALIZED,
)
def prepare_index_topk(
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    query_heads,
    query_chunk_size,
    index_metadata,
):
    """Build the tile geometry deep_gemm_dsv41_index_topk reuses, ahead of it.

    For each query tile, paged Full scoring's sanitized table, lengths and
    schedule, or native sparse scoring's normalized candidates and schedule,
    keyed in index_metadata exactly as index_topk looks them up, from the
    same kernels on the same inputs. Dense (history_rows) scoring keeps no
    such geometry, and pages index_topk refuses get none.
    """
    n = page_table.shape[0]
    capacity = page_table.shape[1] * 64
    if n == 0 or capacity == 0:
        return
    sparse = _use_sparse_candidate_scores(
        index_cache, candidate_blocks, candidate_topk, 512
    )
    if not sparse and (
        index_metadata.history_rows is not None
        or index_cache.stride(0) >= 2**31
        or index_cache.stride(0) % 16
        or index_cache.data_ptr() % 16
    ):
        return
    cache = index_cache.as_strided(
        (index_cache.shape[0], 64 * 68), (index_cache.stride(0), 1)
    )
    api = _api_for(query_heads, index_cache.device)
    tile = max(1, query_chunk_size)
    for begin in range(0, n, tile):
        end = min(begin + tile, n)
        if sparse:
            _sparse_geometry(
                cache,
                page_table[begin:end],
                visible_lens[begin:end],
                candidate_blocks[begin:end],
                api,
                skip_score_topk=topk,
                score_alignment=deep_select_alignment()[0] // 2,
                index_metadata=index_metadata,
            )
        else:
            _paged_geometry(
                api,
                cache,
                page_table[begin:end],
                visible_lens[begin:end],
                capacity,
                64,
                index_metadata,
                begin,
                end,
            )


# ---------------------------------------------------------------------------
# Hopper and SM120: FP8 index rows and DeepGEMM's FP8 MQA logits
#
# sm90 has no FP4 tensor cores, and DeepGEMM has no paged FP4 MQA kernel on
# SM120, so the packed CSA2 path above cannot run on either. Both carry
# DeepGEMM's DeepSeek-V3.2 logits kernels, which read index rows as 128 E4M3
# values followed by one FP32 scale, page-planar. The "v4" cache format stores
# exactly those rows, so scoring moves onto tensor cores; the selection that
# follows runs on the in-tree CuTe DSL DeepSelect kernel, the upstream
# DeepSelect package being sm100-only. SM120 runs it in the compact profile
# that fits 99 KiB of shared memory, and scores Reindex passes densely: the
# sparse CuTe scorer below is Hopper-only.
# ---------------------------------------------------------------------------

_INDEX_ROW_BYTES = _LAYOUTS["index_v4"][3]
_INDEX_VALUE_BYTES = _LAYOUTS["index_v4"][2]


def _register_sm120(mode, name, signatures, traits=None):
    """Register an index-row indexer implementation for SM120 as well.

    DeepGEMM builds without SM120 kernels fail every call there, so only builds
    that report them offer the leaf.
    """
    if not _SM120_BUILD:
        return lambda implementation: implementation
    kwargs = {} if traits is None else {"traits": traits}
    return register_kernel(
        "attention",
        mode,
        name=name,
        solution="deep_gemm",
        signatures=signatures,
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 0),
            max_arch_version=ArchVersion(12, 9),
            vendors=frozenset({"nvidia"}),
        ),
        priority=Priority.SPECIALIZED,
        **kwargs,
    )


def is_fp8_indexer_available() -> bool:
    """Whether this platform scores FP8 index rows with DeepGEMM."""
    return _FP8_INDEXER and has_optional_package("deep_gemm")


# Hopper scores one request's prefill window densely: the history is gathered
# once and every query tile reuses it. That costs about ten launches per request
# and layer, which dominates a burst of short prompts. Requests whose history
# fits this many key columns instead share one paged call (one table row per
# query): each row re-reads at most this many 132-byte keys, under 1 ms for a
# full 8192-row step, against the launches saved. Longer histories keep the
# dense path, whose K reuse wins there.
_HOPPER_PAGED_PREFILL_COLUMNS = 2048


def hopper_paged_prefill_columns() -> int:
    """Most key columns of a request whose prefill index windows may be batched.

    Returns 0 where prefill windows are never batched into one paged call.
    """
    if platform.is_hopper and has_optional_package("deep_gemm"):
        return _HOPPER_PAGED_PREFILL_COLUMNS
    return 0


# SM120 has no sparse scorer, so a Reindex pass scores the whole history and
# discards all but the candidate pool, while the portable Triton scorer reads
# only the pool (a cost independent of the history). Measured on an RTX PRO 6000
# with 32 heads (Triton / native time): 1.1-4.7x for histories up to 16384 rows,
# but 0.79x at 128 requests of 32768 rows and 0.54x at 128 queries of 32768.
_SM120_DENSE_REINDEX_CAPACITY = 16384
_SM120_DENSE_REINDEX_SCORES = 1 << 19


def fp8_indexer_wins(rows: int, capacity: int, reindex: bool) -> bool:
    """Whether the FP8 indexer beats the portable one for this pass.

    ``reindex`` marks a pass that scores a candidate pool and publishes none.
    Hopper's sparse scorer reads only the pool; elsewhere the pass is dense.
    """
    if not _SM120_FP8_INDEXER or not reindex:
        return _FP8_INDEXER
    return (
        capacity <= _SM120_DENSE_REINDEX_CAPACITY
        or rows * capacity <= _SM120_DENSE_REINDEX_SCORES
    )


# Largest paged query batch whose schedule kernel warmup compiles ahead.
_MAX_PAGED_ROWS = 1 << 15


@lru_cache(maxsize=8)
def _warmup_hopper_indexer(heads: int, device: torch.device, enable_pdl: bool) -> None:
    """JIT the FP8 logits kernels before capture; retain no tensors."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the FP8 indexer kernels before graph capture")
    deep_gemm.set_pdl(enable_pdl)
    q = torch.zeros((1, heads, 128), dtype=torch.float8_e4m3fn, device=device)
    weights = torch.zeros((1, heads), dtype=torch.float32, device=device)
    keys = torch.zeros((64, 128), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.zeros((64,), dtype=torch.float32, device=device)
    bounds = torch.zeros((1,), dtype=torch.int32, device=device)
    # sm90 scores FP8 rows with per-token FP32 scales: no MX query scales.
    deep_gemm.fp8_fp4_mqa_logits(
        q=(q, None),
        kv=(keys, scales),
        weights=weights,
        cu_seq_len_k_start=bounds,
        cu_seq_len_k_end=bounds + 64,
        max_seqlen_k=64,
    )
    cache = torch.zeros((1, 64, 1, _INDEX_ROW_BYTES), dtype=torch.uint8, device=device)
    context = torch.full((1, 1), 64, dtype=torch.int32, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    deep_gemm.fp8_fp4_paged_mqa_logits(
        (q.unsqueeze(1), None),
        cache,
        weights,
        context,
        table,
        deep_gemm.get_paged_mqa_logits_metadata(context, 64, deep_gemm.get_num_sms()),
        64,
    )
    # The paged schedule kernel is compiled per power-of-two batch bound (the
    # bound is a template argument). Prefill batches several requests into
    # one paged call and eager decode runs any batch size, so compile every
    # bound a step can reach now instead of while serving.
    rows = 32
    while rows <= _MAX_PAGED_ROWS:
        lengths = torch.full((rows, 1), 64, dtype=torch.int32, device=device)
        deep_gemm.get_paged_mqa_logits_metadata(lengths, 64, deep_gemm.get_num_sms())
        rows *= 2
    # The selector compiles on first use, which cannot happen inside a capture:
    # compile every cluster variant of both selection capacities up front.
    row_select.warmup((_ROW_CAPACITY, _BLOCK_CAPACITY), device)


def _hopper_api(queries):
    enabled = pdl_enabled()
    _warmup_hopper_indexer(queries.shape[1], queries.device, enabled)
    if deep_gemm.get_pdl() != enabled:
        deep_gemm.set_pdl(enabled)
    return deep_gemm


def _index_pages(cache):
    """View a strided [pages, 64, 132] index field as its contiguous page bytes."""
    return cache.as_strided(
        (cache.shape[0], 64 * _INDEX_ROW_BYTES), (cache.stride(0), 1)
    )


def _index_planes(cache):
    """Split a page-planar FP8 index field into its value and scale planes."""
    pages = cache.shape[0]
    flat = _index_pages(cache)
    values = flat[:, : 64 * _INDEX_VALUE_BYTES]
    scales = flat[:, 64 * _INDEX_VALUE_BYTES :]
    return (
        values.reshape(pages, 64, _INDEX_VALUE_BYTES),
        scales.reshape(pages, 64 * 4).view(torch.float32),
    )


def _gather_index_fp8(cache, slots):
    """Read the selected physical slots as (E4M3 values, FP32 scales)."""
    values, scales = _index_planes(cache)
    live = (slots >= 0) & (slots < cache.shape[0] * 64)
    safe = slots.clamp_min(0)
    pages, rows = safe // 64, safe % 64
    gathered = values[pages, rows]
    gathered = torch.where(live[:, None], gathered, torch.zeros_like(gathered))
    row_scales = torch.where(live, scales[pages, rows], torch.zeros_like(live).float())
    return gathered.view(torch.float8_e4m3fn).contiguous(), row_scales.contiguous()


def _selectable_in_place(logits):
    """DeepSelect can read these FP32 rows directly (its stride/base contract)."""
    alignment = row_select.SCORE_ALIGNMENT
    rows, width = logits.shape
    padded = (width + alignment - 1) // alignment * alignment
    needed = logits.storage_offset() + (rows - 1) * logits.stride(0) + padded
    return (
        logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.stride(0) % alignment == 0
        and logits.stride(0) >= width
        and logits.data_ptr() % (alignment * 4) == 0
        and needed * 4 <= logits.untyped_storage().nbytes()
    )


def _hopper_dense_scores(
    queries,
    keys,
    weights,
    lengths,
    table,
    pages,
    capacity,
    *,
    clean,
    in_place=False,
    candidates=None,
):
    """FP32 logits of one request's history, cleaned for their consumer.

    ``in_place`` masks invalid pages in the DeepGEMM rows instead of copying
    them, for a consumer that reads only [0, end) of each row. ``candidates``
    gathers the candidate-block columns straight from the raw logits, masked
    as ``clean_logits`` would mask them, and returns that compact
    [rows, blocks * 8] score matrix: no cleaned copy is written either way.
    """
    starts, ends = dense_ranges(lengths, capacity)
    logits = _hopper_api(queries[0]).fp8_fp4_mqa_logits(
        q=(queries[0], None),
        kv=keys,
        weights=weights,
        cu_seq_len_k_start=starts,
        cu_seq_len_k_end=ends,
        max_seqlen_k=capacity,
    )
    if not clean:
        return logits
    if candidates is not None:
        return masked_candidate_scores(
            logits, candidates, ends, table, pages, capacity, 64
        )
    if in_place and _selectable_in_place(logits):
        # The caller selects within [0, ends) only (DeepSelect never reads a
        # row's tail), so only invalid pages inside that range need -inf.
        return mask_invalid_table_pages(logits, ends, table, pages, 64)
    return clean_logits(logits, ends, table, pages, capacity, 64)


def _hopper_paged_scores(
    queries, cache, weights, block_table, valid_lengths, capacity, *, clean
):
    if cache.stride(0) >= 2**31 or cache.stride(0) % 16 or cache.data_ptr() % 16:
        raise ValueError(
            "DeepGEMM packed pages require aligned sub-2GiB strides; use the portable solution"
        )
    if queries[0].shape[0] == 0:
        return torch.zeros((0, capacity), dtype=torch.float32, device=cache.device)
    api = _hopper_api(queries[0])
    table, lengths = safe_metadata(
        block_table, valid_lengths, cache.shape[0], capacity, 64
    )
    # DeepGEMM's schedule generator faults when the batch holds no keys at all
    # (every context length 0), which a padded warmup batch is. Score block 0
    # for such rows -- safe_metadata made every page valid -- and let
    # clean_logits erase it below with the true lengths. No sync, so this
    # holds under graph capture too.
    context_lens = lengths.clamp_min(1)[:, None]
    schedule = api.get_paged_mqa_logits_metadata(context_lens, 64, api.get_num_sms())
    # DeepGEMM reads the fused [pages, block, 1, values + scale] tensor.
    flat = _index_pages(cache)
    view = flat.as_strided(
        (cache.shape[0], 64, 1, _INDEX_ROW_BYTES),
        (flat.stride(0), _INDEX_ROW_BYTES, _INDEX_ROW_BYTES, 1),
    )
    logits = api.fp8_fp4_paged_mqa_logits(
        (queries[0].unsqueeze(1), None),
        view,
        weights,
        context_lens,
        table,
        schedule,
        capacity,
    )
    if not clean:
        return logits.reshape(queries[0].shape[0], -1)[:, :capacity]
    return clean_logits(
        logits.reshape(queries[0].shape[0], -1)[:, :capacity],
        lengths,
        block_table,
        cache.shape[0],
        capacity,
        64,
    )


# ---------------------------------------------------------------------------
# SM120: packed 68-byte V4.1 rows
#
# The rows the V4.1 checkpoint stores (64 bytes of E2M1 pairs, then one UE8M0
# word holding the four 32-element scales, page-planar) are scored by DeepGEMM's
# block-scaled SM120 MQA kernels: paged for Full passes, contiguous for one
# request's chunked prefill, and the sparse paged kernel for Reindex passes,
# which reads only the candidate pool. Queries are packed the same way, and the
# tensor core applies both scales, so the logits are FP32 sums of exact
# products. Selection is the CuTe DSL DeepSelect of the FP8 path below.
# ---------------------------------------------------------------------------

_PACKED_ROW_BYTES = 68


@lru_cache(maxsize=8)
def _warmup_packed_indexer(heads: int, device: torch.device, enable_pdl: bool) -> None:
    """JIT the block-scaled logits kernels and the selectors before capture."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up packed indexer kernels before graph capture")
    deep_gemm.set_pdl(enable_pdl)
    warmup_mqa_logits(
        num_heads=heads,
        index_head_dim=128,
        cache_block_size=64,
        max_decode_tokens=32,
        device=device,
        # The packed path scores in FP32 (see fp8_fp4_mqa_logits below).
        logits_dtype=torch.float32,
    )
    row_select.warmup((_ROW_CAPACITY, _BLOCK_CAPACITY), device)


def _packed_api(queries):
    enabled = pdl_enabled()
    _warmup_packed_indexer(queries[0].shape[1], queries[0].device, enabled)
    if deep_gemm.get_pdl() != enabled:
        deep_gemm.set_pdl(enabled)
    return deep_gemm


def _packed_paged_scores(
    queries, cache, weights, block_table, valid_lengths, capacity, *, clean
):
    """FP32 logits of packed queries against uint8 [pages, 64 * 68] pages."""
    if queries[0].shape[0] == 0:
        return torch.zeros((0, capacity), dtype=torch.float32, device=cache.device)
    api = _packed_api(queries)
    table, lengths = safe_metadata(
        block_table, valid_lengths, cache.shape[0], capacity, 64
    )
    # The schedule generator faults on a batch without keys (see the FP8 path)
    context_lens = lengths.clamp_min(1)[:, None]
    schedule = api.get_paged_mqa_logits_metadata(context_lens, 64, api.get_num_sms())
    logits = api.fp8_fp4_paged_mqa_logits(
        q=(
            queries[0].contiguous().view(torch.int8).unsqueeze(1),
            queries[1].contiguous().unsqueeze(1),
        ),
        kv_cache=_mxfp4_cache_view(cache, 64),
        weights=weights.contiguous(),
        context_lens=context_lens,
        block_table=table,
        schedule_meta=schedule,
        max_context_len=capacity,
        clean_logits=False,
        logits_dtype=torch.float32,
    )
    if not clean:
        return logits
    return clean_logits(logits, lengths, block_table, cache.shape[0], capacity, 64)


def _packed_dense_scores(
    queries, keys, weights, lengths, table, pages, capacity, *, clean
):
    """FP32 logits of packed queries against one request's gathered history."""
    starts, ends = dense_ranges(lengths, capacity)
    logits = _packed_api(queries).fp8_fp4_mqa_logits(
        q=(queries[0].view(torch.int8), queries[1]),
        kv=(keys[0].view(torch.int8), keys[1]),
        weights=weights,
        cu_seq_len_k_start=starts,
        cu_seq_len_k_end=ends,
        clean_logits=False,
        max_seqlen_k=capacity,
        logits_dtype=torch.float32,
    )
    return clean_logits(logits, ends, table, pages, capacity, 64) if clean else logits


# The sparse scorer pads the pool to groups of four 8-row blocks, which also
# meets the selector's FP32 row alignment.
_SPARSE_SCORE_ALIGNMENT = 32


def _sparse_reindex_wins(capacity: int, pool_rows: int) -> bool:
    """Whether a packed Reindex pass should score only its pool.

    The alternative scores the whole history with the paged (or, for one
    request's chunk, the contiguous) kernel and gathers the pool from it. The
    sparse kernel splits the pool's blocks evenly over the SMs and overlaps its
    gather with the MMAs, so its time follows the pool; the dense scorers follow
    the history. Measured on an RTX PRO 6000 with 32 heads and a 2048-block pool
    (16384 rows), dense / sparse time of the whole leaf (CUDA graph; decode of
    8-128 requests, one request's chunk of 128-1024 queries): 0.94-1.9x at twice
    the pool, 1.2-3.2x at four times and 1.7-7x at eight times. Between one and
    two pools the dense scorers win by up to 1.3x for 8-32 requests or 512-1024
    queries and the sparse kernel by up to 1.65x for 128 of either, so the
    sparse kernel starts at twice the pool. A history within the pool is taken
    whole and never needs it.
    """
    return capacity >= 2 * pool_rows


def _packed_index_topk(
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    query_chunk_size,
    out,
    index_metadata,
):
    """Score packed 68-byte rows with DeepGEMM, select with CuTe DSL DeepSelect."""
    n = index_q.shape[0]
    capacity = page_table.shape[1] * 64
    pages = index_cache.shape[0]
    cache = index_cache.as_strided(
        (pages, 64 * _PACKED_ROW_BYTES), (index_cache.stride(0), 1)
    )
    # A pass that sources candidates needs every row for the block maxima, so
    # it scores densely; a Reindex pass reads only its pool where that wins.
    broadcast = page_table.stride(0) == 0 and n > 1
    sparse = _use_sparse_candidate_scores(
        index_cache, candidate_blocks, candidate_topk, 128
    ) and _sparse_reindex_wins(capacity, candidate_blocks.shape[1] * 8)
    dense = not sparse and broadcast
    tile = query_chunk_size
    if not sparse:
        budget = (128 if dense else 32) << 20
        tile = min(tile, max(1, budget // (capacity * 4)))
    # The sparse kernel takes BF16 head weights, the dense ones FP32
    queries, folded = pack_index_inputs(
        index_q, weights, torch.bfloat16 if sparse else torch.float32
    )
    keys = gather_index_pages(cache, page_table[0], 64) if dense else None
    for begin in range(0, n, tile):
        end = min(begin + tile, n)
        visible = visible_lens[begin:end].clamp(0, capacity).to(torch.int32)
        packed = (queries[0][begin:end], queries[1][begin:end])
        destination = tuple(tensor[begin:end] for tensor in out)
        if sparse:
            scores, _, normalized = _sparse_candidate_scores(
                packed,
                folded[begin:end],
                cache,
                page_table[begin:end],
                visible_lens[begin:end],
                candidate_blocks[begin:end],
                _packed_api(packed),
                skip_score_topk=topk,
                score_alignment=_SPARSE_SCORE_ALIGNMENT,
                index_metadata=index_metadata,
            )
            # Columns past each pool's end score -inf; columns map back to rows
            # through the sorted, deduplicated pool
            _native_select(
                None,
                visible,
                normalized,
                topk,
                candidate_topk,
                destination,
                scores.float(),
            )
            continue
        bounded = bool(candidate_topk) and candidate_blocks is None
        if dense:
            logits = _packed_dense_scores(
                packed,
                keys,
                folded[begin:end],
                visible,
                page_table[begin:end],
                pages,
                capacity,
                clean=not bounded,
            )
        else:
            logits = _packed_paged_scores(
                packed,
                cache,
                folded[begin:end],
                page_table[begin:end],
                visible,
                capacity,
                clean=not bounded,
            )
        block_stats = None
        if bounded:
            logits, maxima, block_ends = clean_block_maxima(
                logits, visible, page_table[begin:end], pages
            )
            block_stats = (maxima, block_ends)
        candidates = None if candidate_blocks is None else candidate_blocks[begin:end]
        _native_select(
            logits,
            visible,
            candidates,
            topk,
            candidate_topk,
            destination,
            None,
            block_stats=block_stats,
        )
    return out


# V4.1 selects at most 512 rows and at most 2048 candidate blocks per query;
# each selection binds to one compiled survivor capacity so that warmup knows
# exactly which variants a capture may replay.
_ROW_CAPACITY = 512
_BLOCK_CAPACITY = 2048


def _select(scores, k, capacity, destination, lengths, candidates=None, ends=None):
    """Take the k best columns per row with the CuTe DSL DeepSelect kernel.

    ``ends`` bounds each row (default: the whole row); a row shorter than
    ``k`` is taken whole. ``candidates`` marks ``scores`` as
    candidate-compacted and maps the winning columns back to row ids. Ties at
    the k-th score break arbitrarily but deterministically; the op guarantees
    no particular tie order.
    """
    width = min(k, scores.shape[1])
    if width == 0:
        destination.fill_(-1)
        lengths.zero_()
        return
    if ends is None:
        ends = torch.full(
            (scores.shape[0],), scores.shape[1], dtype=torch.int32, device=scores.device
        )
    cluster_size = row_select.choose_cluster_size(
        scores.shape[0], scores.shape[1], capacity, platform.sm_count
    )
    indices, values = row_select.deepselect_topk(
        scores, ends, width, capacity=capacity, cluster_size=cluster_size
    )
    # Null blocks resolve to negative ids; their -inf score drops them below.
    _finish_topk(values, indices, destination, lengths, candidates)


def _native_select(
    logits, visible, candidates, topk, candidate_topk, out, scores, block_stats=None
):
    """Select rows, and blocks when this pass sources the candidate pool.

    ``scores`` is the candidate-compacted score matrix when it was produced
    directly, or None to gather it here from the dense ``logits``. A pass that
    sources candidates always needs the dense row, so it never supplies it.
    ``block_stats`` optionally supplies maxima and valid block counts already
    produced while cleaning logits; their unwritten tails are never selected.
    """
    rows, lengths, blocks, block_lengths = out
    if candidates is None:
        # Columns past a query's visible length are -inf; skipping them keeps
        # short contexts in a wide capacity cheap.
        _select(logits, topk, _ROW_CAPACITY, rows, lengths, ends=visible)
    else:
        if scores is None:
            scores = candidate_scores(logits, candidates)
        _select(scores, topk, _ROW_CAPACITY, rows, lengths, candidates)
    if candidate_topk:
        maxima, block_ends = (
            block_maxima_with_lengths(logits, visible)
            if block_stats is None
            else block_stats
        )
        _select(
            maxima,
            candidate_topk,
            _BLOCK_CAPACITY,
            blocks,
            block_lengths,
            ends=block_ends,
        )
    else:
        # Outputs may be uninitialized; a pass that sources no candidates still
        # owes the caller the empty pool every other solution writes.
        blocks.fill_(-1)
        block_lengths.zero_()


# FP32 score bytes one Hopper index_topk tile may hold: the dense scorer's
# [tile, capacity] logits, the paged scorer's logits and cleaned copy, or the
# sparse scorer's [tile, pool] scores.
_HOPPER_DENSE_SCORE_BYTES = 128 << 20
_HOPPER_PAGED_SCORE_BYTES = 128 << 20
_HOPPER_SPARSE_SCORE_BYTES = 128 << 20


def hopper_index_tile(
    query_chunk_size: int,
    capacity: int,
    *,
    dense: bool,
    pool_columns: int | None,
) -> int:
    """Queries one Hopper index_topk tile scores and selects.

    The full-history scorers write FP32 [tile, capacity] logits, so their tile
    follows the table's history capacity. A Reindex pass on the sparse scorer
    (``pool_columns`` set) writes only FP32 [tile, pool] scores, so its tile
    follows the candidate pool: a decode batch graph-captured with a
    long-context page table then stays one or two launches instead of one per
    32 queries (a 1024k-token table holds 262144 index rows).
    """
    if pool_columns is not None:
        width, budget = pool_columns, _HOPPER_SPARSE_SCORE_BYTES
    else:
        width = capacity
        budget = _HOPPER_DENSE_SCORE_BYTES if dense else _HOPPER_PAGED_SCORE_BYTES
    return min(query_chunk_size, max(1, budget // (max(1, width) * 4)))


def hopper_paged_score_bytes(rows: int, columns: int) -> int | None:
    """FP32 logits bytes one Hopper paged ``index_topk`` call holds at once.

    The call scores ``rows`` query rows against ``columns`` key columns in
    tiles (``hopper_index_tile``), so its logits never exceed the tile budget
    however many rows the batch has or how long its table is.

    Args:
        rows: Query rows scored by the call (a decode batch's verify rows).
        columns: Key columns of the page table (capacity).

    Returns:
        The tile's logits bytes, or None where Hopper's scorer does not run.
    """
    if not (platform.is_hopper and has_optional_package("deep_gemm")):
        return None
    tile = hopper_index_tile(rows, columns, dense=False, pool_columns=None)
    return tile * max(1, columns) * 4


@_register_sm120(
    "dsv41_index_topk",
    "deep_gemm_sm120_dsv41_index_topk",
    [format_signature(x=dense_tensor_format(torch.bfloat16))],
    {
        "native_indexer": frozenset({True}),
        "index_k_format": frozenset({"fp8_scaled", "mxfp4"}),
    },
)
@register_kernel(
    "attention",
    "dsv41_index_topk",
    name="deep_gemm_hopper_dsv41_index_topk",
    solution="deep_gemm",
    signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
    traits={"native_indexer": frozenset({True})},
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 0),
        vendors=frozenset({"nvidia"}),
    ),
    priority=Priority.SPECIALIZED,
)
def hopper_index_topk(
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
    index_metadata,
):
    """Score index rows on tensor cores, select with CuTe DSL DeepSelect.

    FP8 ``index_v4`` rows (Hopper and SM120) or packed 68-byte V4.1 rows
    (SM120, which has block-scaled MQA kernels); the row width tells them apart.
    """
    if process_group is not None or candidate_block_size != 8:
        raise ValueError(
            "Native CSA2 selection requires replicated heads and 8-row blocks"
        )
    out = _index_topk_outputs(
        index_q,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
    )
    n = index_q.shape[0]
    rows, lengths, blocks, block_lengths = out
    capacity = page_table.shape[1] * 64
    if capacity == 0:
        rows.fill_(-1)
        lengths.zero_()
        blocks.fill_(-1)
        block_lengths.zero_()
        return out
    if index_cache.shape[2] == _PACKED_ROW_BYTES:
        if not _SM120_FP8_INDEXER:
            raise ValueError(
                "Packed V4.1 index rows need SM120 block-scaled MQA kernels"
            )
        return _packed_index_topk(
            index_q,
            weights,
            index_cache,
            page_table,
            visible_lens,
            candidate_blocks,
            topk,
            candidate_topk,
            query_chunk_size,
            out,
            index_metadata,
        )
    del index_metadata
    dense = page_table.stride(0) == 0 and n > 1
    # The logits kernels apply no query scale, so it rides in the weights.
    queries, folded = quantize_index_queries(index_q, weights)
    keys = None
    if dense:
        logical = torch.arange(capacity, dtype=torch.int64, device=index_q.device)
        pages = page_table[0, logical // 64]
        slots = (pages.to(torch.int64) * 64 + logical % 64).masked_fill(
            (pages < 0) | (pages >= index_cache.shape[0]), -1
        )
        keys = _gather_index_fp8(index_cache, slots)
    # A Reindex pass reads only its candidate pool, so scoring the whole
    # history and discarding the rest is pure waste. DeepGEMM has no sm90
    # sparse kernel, so the pool is scored by the CuTe DSL one. A pass that
    # also sources candidates still needs every row for the block maxima.
    sparse = (
        candidate_blocks is not None
        and not candidate_topk
        and not dense
        and sparse_index_scores_supported(queries, folded, page_table, candidate_blocks)
    )
    planes = None
    if sparse:
        values, scales = _index_planes(index_cache)
        planes = (values.view(torch.float8_e4m3fn), scales)
    tile = hopper_index_tile(
        query_chunk_size,
        capacity,
        dense=dense,
        pool_columns=candidate_blocks.shape[1] * 8 if sparse else None,
    )
    for begin in range(0, n, tile):
        end = min(begin + tile, n)
        visible = visible_lens[begin:end].clamp(0, capacity).to(torch.int32)
        packed = (queries[begin:end],)
        if sparse:
            _native_select(
                None,
                visible,
                candidate_blocks[begin:end],
                topk,
                candidate_topk,
                tuple(tensor[begin:end] for tensor in out),
                sparse_index_scores(
                    queries[begin:end],
                    folded[begin:end],
                    planes[0],
                    planes[1],
                    page_table[begin:end],
                    visible,
                    candidate_blocks[begin:end],
                    pdl_enabled(),
                ),
            )
            continue
        # Candidate gathering can read past visible into a partial block. Keep
        # its fully initialized scores; only bounded selectors consume the
        # partially initialized output of the fused cleaner.
        bounded = bool(candidate_topk) and candidate_blocks is None
        if dense and candidate_blocks is not None and not candidate_topk:
            # A Reindex pass reads only its candidate columns of the history:
            # gather and mask them from the raw logits, with no cleaned copy.
            _native_select(
                None,
                visible,
                candidate_blocks[begin:end],
                topk,
                candidate_topk,
                tuple(tensor[begin:end] for tensor in out),
                _hopper_dense_scores(
                    packed,
                    keys,
                    folded[begin:end],
                    visible,
                    page_table[begin:end],
                    index_cache.shape[0],
                    capacity,
                    clean=True,
                    candidates=candidate_blocks[begin:end],
                ),
            )
            continue
        if dense:
            logits = _hopper_dense_scores(
                packed,
                keys,
                folded[begin:end],
                visible,
                page_table[begin:end],
                index_cache.shape[0],
                capacity,
                clean=not bounded,
                # Only the plain row selector consumes these logits, and it
                # stops at each row's end: no cleaned copy is needed.
                in_place=candidate_blocks is None and not candidate_topk,
            )
        else:
            logits = _hopper_paged_scores(
                packed,
                index_cache,
                folded[begin:end],
                page_table[begin:end],
                visible,
                capacity,
                clean=not bounded,
            )
        block_stats = None
        if bounded:
            logits, maxima, block_ends = clean_block_maxima(
                logits, visible, page_table[begin:end], index_cache.shape[0]
            )
            block_stats = (maxima, block_ends)
        candidates = None if candidate_blocks is None else candidate_blocks[begin:end]
        _native_select(
            logits,
            visible,
            candidates,
            topk,
            candidate_topk,
            tuple(tensor[begin:end] for tensor in out),
            None,
            block_stats=block_stats,
        )
    return out


def _use_sparse_candidate_scores(cache, candidates, candidate_topk, stride_alignment):
    """Native sparse reads require aligned pages and a candidate consumer.

    ``stride_alignment`` is the page-stride alignment in bytes the scorer
    needs: 512 on sm100, 128 on SM120 (its kernel gathers rows with 16-byte
    ``cp.async`` from 128-byte aligned pages, which every 68-byte V4.1 page
    of 64 rows is).
    """
    return (
        candidates is not None
        and candidates.shape[1] > 0
        and candidate_topk == 0
        and cache.stride(0) % stride_alignment == 0
        and cache.stride(0) < 2**31
        and cache.data_ptr() % 16 == 0
    )


def _candidate_topk(scores, topk):
    ends = torch.full(
        (scores.shape[0],), scores.shape[1], dtype=torch.int32, device=scores.device
    )
    cluster = row_select.choose_cluster_size(
        scores.shape[0], scores.shape[1], _ROW_CAPACITY, platform.sm_count
    )
    indices, values = row_select.deepselect_topk(
        scores.contiguous(),
        ends,
        min(topk, scores.shape[1]),
        capacity=_ROW_CAPACITY,
        cluster_size=cluster,
    )
    if indices.shape[1] < topk:
        padding = (0, topk - indices.shape[1])
        indices = torch.nn.functional.pad(indices, padding, value=-1)
        values = torch.nn.functional.pad(values, padding, value=-float("inf"))
    return indices.long(), values


@_register_sm120(
    "dsv41_index_candidates",
    "deep_gemm_sm120_dsv41_index_candidates",
    [format_signature(x=dense_tensor_format(torch.bfloat16))],
)
@register_kernel(
    "attention",
    "dsv41_index_candidates",
    name="deep_gemm_hopper_dsv41_index_candidates",
    solution="deep_gemm",
    signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 0),
        vendors=frozenset({"nvidia"}),
    ),
    priority=Priority.SPECIALIZED,
)
def index_candidates(index_q, weights, index_cache, table, visible, candidates, topk):
    queries, folded = quantize_index_queries(index_q, weights)
    _hopper_api(queries)
    if candidates is None:
        from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
            compact_index_pages,
            gather_index_candidates,
        )

        requests = torch.arange(table.shape[0], device=table.device, dtype=torch.int64)
        pages, positions, lengths = compact_index_pages(table, requests, visible, 64)
        scores = _hopper_paged_scores(
            (queries,),
            index_cache,
            folded,
            pages,
            lengths[:, 0],
            table.shape[1] * 64,
            clean=True,
        )
        offsets, _ = _candidate_topk(scores, topk)
        logical, selected = gather_index_candidates(offsets, scores, positions, 64)
    else:
        if sparse_index_scores_supported(queries, folded, table, candidates):
            values, scales = _index_planes(index_cache)
            scores = sparse_index_scores(
                queries,
                folded,
                values.view(torch.float8_e4m3fn),
                scales,
                table,
                visible,
                candidates,
                pdl_enabled(),
            )
        else:
            scores = candidate_scores(
                _hopper_paged_scores(
                    (queries,),
                    index_cache,
                    folded,
                    table,
                    visible,
                    table.shape[1] * 64,
                    clean=True,
                ),
                candidates,
            )
        offsets, selected = _candidate_topk(scores, topk)
        logical = (
            candidates.gather(1, offsets.clamp_min(0) // 8).long() * 8 + offsets % 8
        )
    logical = logical.to(torch.int32).masked_fill(selected == -float("inf"), -1)
    return torch.stack((logical, selected.contiguous().view(torch.int32)), dim=-1)


@_register_sm120(
    "dsv41_merge_index_candidates",
    "deep_gemm_sm120_dsv41_merge_index_candidates",
    [format_signature(x=dense_tensor_format(torch.int32))],
)
@register_kernel(
    "attention",
    "dsv41_merge_index_candidates",
    name="deep_gemm_hopper_dsv41_merge_index_candidates",
    solution="deep_gemm",
    signatures=[format_signature(x=dense_tensor_format(torch.int32))],
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 0),
        vendors=frozenset({"nvidia"}),
    ),
    priority=Priority.SPECIALIZED,
)
def merge_index_candidates(packed, rows, lengths):
    scores = packed[:, :, 1].contiguous().view(torch.float32)
    selected, values = _candidate_topk(scores, rows.shape[1])
    logical = packed[:, :, 0].gather(1, selected.clamp_min(0))
    _finish_topk(values, logical, rows, lengths)
    return rows, lengths
