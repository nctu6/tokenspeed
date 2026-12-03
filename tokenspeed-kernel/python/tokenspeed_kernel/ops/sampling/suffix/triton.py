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

"""Triton build of the suffix-decoding ops (family ``sampling``).

Every launch has one program per batch row (the history scan adds a split
axis) and reads its per-round counts from device tensors or runtime scalars,
so a launch captured in a decode graph is replayed for every round. No
result depends on the order programs run in: the only cross-program writes
are ``atomic_max`` updates, and the corpus write cursor advances by a prefix
sum in row order. Every TP rank therefore keeps the same corpus and proposes
the same window without a collective.
"""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

__all__ = [
    "triton_suffix_append_history",
    "triton_suffix_ingest",
    "triton_suffix_match_history",
    "triton_suffix_propose",
]

_CAPABILITY = CapabilityRequirement(vendors=frozenset({"nvidia", "amd"}))
_SIGNATURES = format_signatures("slots", "dense", {torch.int64})
_BLOCK = 512
_ROW_BLOCK = 128
# Most splits per row of the history scan; small batches use more of them.
_MAX_SPLITS = 32


@triton.jit
def _ngram_step(value, token):
    # Matches ``ngram_bucket`` in reference.py: every factor stays below 2**31.
    return ((value ^ token.to(tl.int64)) & 0x7FFFFFFF) * 48271 % 0x7FFFFFFF


@triton.jit
def _ngram_bucket(value, NUM_BUCKETS: tl.constexpr):
    return (value ^ (value >> 13)) & (NUM_BUCKETS - 1)


@triton.jit
def _ngram_buckets(t3, t2, t1, t0, NUM_BUCKETS: tl.constexpr):
    """Buckets of the 4-gram ``t3 t2 t1 t0`` and of the 2-gram ``t1 t0``."""
    seed = 0x2545F491
    four = _ngram_step(_ngram_step(_ngram_step(_ngram_step(seed, t3), t2), t1), t0)
    two = _ngram_step(_ngram_step(seed, t1), t0)
    return _ngram_bucket(four, NUM_BUCKETS), _ngram_bucket(two, NUM_BUCKETS)


@triton.jit(
    do_not_specialize=[
        "history_stride",
        "capacity",
        "num_extends",
        "num_prefill_outputs",
        "padding_index",
    ]
)
def _suffix_append_history_kernel(
    slots_ptr,
    valid_cache_lengths_ptr,
    input_ids_ptr,
    input_start_offsets_ptr,
    input_lengths_ptr,
    output_tokens_ptr,
    accept_lengths_ptr,
    history_ptr,
    history_lengths_ptr,
    best_keys_ptr,
    response_start_ptr,
    ingested_ptr,
    history_stride,
    capacity,
    num_extends,
    num_prefill_outputs,
    padding_index,
    DECODE_WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tl.store(best_keys_ptr + row, -1)
    slot = tl.load(slots_ptr + row)
    live = slot != padding_index
    # The padding slot is a real history row, so its pointer stays in range.
    row_base = history_ptr + slot * history_stride
    frontier = tl.load(valid_cache_lengths_ptr + slot)
    start = tl.load(input_start_offsets_ptr + row)
    is_extend = live & (row < num_extends)
    is_decode = live & (row >= num_extends)

    # Extend rows: the chunk's inputs, then the sampled token if the chunk
    # completes the prompt.
    count = tl.where(is_extend, tl.load(input_lengths_ptr + row), 0)
    for offset in range(0, count, BLOCK):
        index = offset + tl.arange(0, BLOCK)
        mask = (index < count) & (frontier + index < capacity)
        token = tl.load(input_ids_ptr + start + index, mask=mask)
        tl.store(row_base + frontier + index, token, mask=mask)
    end = frontier + count
    sampled = is_extend & (row < num_prefill_outputs)
    token = tl.load(output_tokens_ptr + row, mask=sampled, other=0)
    tl.store(row_base + end, token, mask=sampled & (end < capacity))
    end += sampled.to(tl.int32)
    tl.store(response_start_ptr + slot, frontier + count, mask=is_extend)
    tl.store(ingested_ptr + slot, 0, mask=is_extend)

    # Decode rows: the verified input token, then the accepted outputs.
    accepted = tl.load(accept_lengths_ptr + row, mask=is_decode, other=0)
    first_output = num_prefill_outputs + (row - num_extends) * DECODE_WIDTH
    token = tl.load(input_ids_ptr + start, mask=is_decode, other=0)
    tl.store(row_base + frontier, token, mask=is_decode & (frontier < capacity))
    columns = tl.arange(0, WIDTH_PAD)
    kept = is_decode & (columns < accepted)
    tokens = tl.load(output_tokens_ptr + first_output + columns, mask=kept, other=0)
    positions = frontier + 1 + columns
    tl.store(row_base + positions, tokens, mask=kept & (positions < capacity))
    end = tl.where(is_decode, frontier + 1 + accepted, end)
    tl.store(history_lengths_ptr + row, tl.where(live, tl.minimum(end, capacity), 0))


@triton.jit(do_not_specialize=["history_stride", "padding_index", "splits"])
def _suffix_match_history_kernel(
    slots_ptr,
    history_ptr,
    history_lengths_ptr,
    best_keys_ptr,
    history_stride,
    padding_index,
    splits,
    MAX_DEPTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    slot = tl.load(slots_ptr + row)
    length = tl.load(history_lengths_ptr + row)
    length = tl.where(slot != padding_index, length, 0)
    row_base = history_ptr + slot * history_stride
    last = length - 1
    # Candidate occurrence ends: every position before the newest token.
    num_ends = tl.maximum(length - 1, 0)
    chunk = tl.cdiv(num_ends, splits)
    low = split * chunk
    high = tl.minimum(low + chunk, num_ends)
    newest = tl.load(row_base + last, mask=length > 0, other=-1)
    best = tl.full([BLOCK], -1, tl.int64)
    for block in range(low, high, BLOCK):
        ends = block + tl.arange(0, BLOCK)
        alive = ends < high
        token = tl.load(row_base + ends, mask=alive, other=-1)
        alive = alive & (token == newest)
        matched = alive.to(tl.int32)
        for depth in tl.static_range(1, MAX_DEPTH):
            # Tokens are non-negative: -2 matches nothing.
            wanted = tl.load(row_base + last - depth, mask=last >= depth, other=-2)
            alive = alive & (ends >= depth)
            token = tl.load(row_base + ends - depth, mask=alive, other=-1)
            alive = alive & (token == wanted)
            matched += alive.to(tl.int32)
        # Longest match first, then the newest occurrence.
        key = (matched.to(tl.int64) << 32) | ends.to(tl.int64)
        best = tl.maximum(best, tl.where(matched > 0, key, -1))
    best_key = tl.max(best, axis=0)
    tl.atomic_max(best_keys_ptr + row, best_key, mask=best_key >= 0)


@triton.jit(do_not_specialize=["history_stride", "padding_index"])
def _suffix_propose_kernel(
    slots_ptr,
    history_ptr,
    history_lengths_ptr,
    best_keys_ptr,
    corpus_ptr,
    index_ptr,
    counts_ptr,
    stopped_ptr,
    response_start_ptr,
    ingested_ptr,
    window_ptr,
    match_lengths_ptr,
    sources_ptr,
    draft_lengths_ptr,
    ingest_starts_ptr,
    ingest_lengths_ptr,
    history_stride,
    padding_index,
    DRAFT_WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    CORPUS_TOKENS: tl.constexpr,
    NUM_BUCKETS: tl.constexpr,
    WAYS: tl.constexpr,
    INGEST_CONTEXT: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row)
    live = slot != padding_index
    length = tl.where(live, tl.load(history_lengths_ptr + row), 0)
    row_base = history_ptr + slot * history_stride
    last = length - 1
    newest = tl.load(row_base + last, mask=length > 0, other=0)
    columns = tl.arange(0, WIDTH_PAD)
    draft_columns = (columns >= 1) & (columns < DRAFT_WIDTH)
    steps = tl.maximum(columns - 1, 0)

    # Own history: continue after the matched occurrence. Past the newest
    # token the continuation repeats with the match's period, which is the
    # right guess for a loop the request is already in.
    own_key = tl.load(best_keys_ptr + row)
    own_length = tl.where(live & (own_key >= 0), (own_key >> 32).to(tl.int32), 0)
    own_start = (own_key & 0x7FFFFFFF).to(tl.int32) + 1
    period = tl.maximum(length - own_start, 1)
    tokens = tl.load(
        row_base + own_start + steps % period,
        mask=draft_columns & (own_length > 0),
        other=newest,
    )
    best_length = own_length
    # 0: own history, 1: corpus, 2: no match (``SUFFIX_SOURCES``).
    source = tl.where(own_length > 0, 0, 2)
    # Real drafts: the continuation the history holds; the period repeats
    # past it are filler.
    drafts = tl.where(own_length > 0, tl.minimum(period, DRAFT_WIDTH - 1), 0)
    ingest_start = 0
    ingest_length = 0

    if CORPUS_TOKENS > 0:
        cursor = tl.load(counts_ptr)
        oldest = tl.maximum(cursor - CORPUS_TOKENS, 0)
        t0 = newest
        t1 = tl.load(row_base + last - 1, mask=last >= 1, other=0)
        t2 = tl.load(row_base + last - 2, mask=last >= 2, other=0)
        t3 = tl.load(row_base + last - 3, mask=last >= 3, other=0)
        four, two = _ngram_buckets(t3, t2, t1, t0, NUM_BUCKETS)
        # Lanes [0, WAYS) probe the 4-gram table, [WAYS, 2 * WAYS) the 2-gram.
        lanes = tl.arange(0, 2 * WAYS)
        table = lanes // WAYS
        bucket = tl.where(table == 0, four, two)
        probed = live & tl.where(table == 0, length >= 4, length >= 2)
        entry = tl.load(
            index_ptr
            + (table.to(tl.int64) * NUM_BUCKETS + bucket) * WAYS
            + lanes % WAYS,
            mask=probed,
            other=-1,
        )
        # The occurrence and its first continuation token must still be in
        # the ring; backward match verification rejects hash collisions.
        alive = probed & (entry >= oldest) & (entry + 1 < cursor)
        matched = tl.zeros([2 * WAYS], tl.int32)
        for depth in tl.static_range(MAX_DEPTH):
            wanted = tl.load(row_base + last - depth, mask=last >= depth, other=-2)
            position = entry - depth
            alive = alive & (position >= oldest)
            token = tl.load(
                corpus_ptr + (position & (CORPUS_TOKENS - 1)), mask=alive, other=-1
            )
            alive = alive & (token == wanted)
            matched += alive.to(tl.int32)
        # A corpus match spans at least the 2-gram it was found by; both
        # tables can name the same occurrence, which votes once.
        earlier_same = (entry[:, None] == entry[None, :]) & (
            lanes[None, :] < lanes[:, None]
        )
        duplicate = tl.sum((earlier_same & (matched[None, :] >= 2)).to(tl.int32), 1)
        matched = tl.where((matched >= 2) & (duplicate == 0), matched, 0)
        # Every candidate's continuation, [lane, window column].
        follow = entry[:, None] + columns[None, :]
        follow_tokens = tl.load(
            corpus_ptr + (follow & (CORPUS_TOKENS - 1)),
            mask=(matched[:, None] > 0) & draft_columns[None, :] & (follow < cursor),
            other=-1,
        )
        # Frequency vote: for each candidate match length L, the candidates
        # matching at least L tokens choose the draft token by token (most
        # votes, then the newest occurrence) among those agreeing so far. A
        # chain scores its summed path probability, the winning votes of
        # every step over the first step's voters, in 1/65536 units; the
        # best score wins, the longer L on ties.
        corpus_length = own_length * 0
        corpus_draft = tokens
        corpus_drafts = own_length * 0
        # Only a candidate longer than the own match can win: most rows skip
        # the vote.
        if tl.max(matched, axis=0) > own_length:
            corpus_score = corpus_length - 1
            # Candidates sharing a match length vote the same chain: each
            # distinct length votes once.
            same_length = (matched[:, None] == matched[None, :]) & (
                lanes[None, :] < lanes[:, None]
            )
            distinct = (matched > 0) & (tl.sum(same_length.to(tl.int32), 1) == 0)
            for candidate in tl.static_range(2 * WAYS):
                if tl.sum(tl.where((lanes == candidate) & distinct, 1, 0), axis=0) > 0:
                    min_length = tl.sum(
                        tl.where(lanes == candidate, matched, 0), axis=0
                    )
                    agreeing = matched >= min_length
                    votes_total = 0
                    first_voters = 0
                    chain_drafts = 0
                    chain = tl.full([WIDTH_PAD], 0, tl.int32) + newest
                    for step in tl.static_range(1, DRAFT_WIDTH):
                        token = tl.max(
                            tl.where(columns[None, :] == step, follow_tokens, -1), 1
                        )
                        voting = agreeing & (token >= 0)
                        same = (token[:, None] == token[None, :]) & voting[None, :]
                        votes = tl.where(voting, tl.sum(same.to(tl.int32), 1), 0)
                        voters = tl.sum(voting.to(tl.int32), 0)
                        top = tl.max(votes, 0)
                        won = voting & (votes == top)
                        winner = tl.max(tl.where(won, entry, -1), 0)
                        choice = tl.max(tl.where(won & (entry == winner), token, -1), 0)
                        votes_total += tl.where(voters > 0, top, 0)
                        chain_drafts += (voters > 0).to(tl.int32)
                        if step == 1:
                            first_voters = voters
                        chain = tl.where(
                            (columns == step) & (voters > 0), choice, chain
                        )
                        # Only lanes that voted for the choice continue; a
                        # separator ends a lane for good.
                        agreeing = voting & (token == choice)
                    score = votes_total * 65536 // tl.maximum(first_voters, 1)
                    better = (score > corpus_score) | (
                        (score == corpus_score) & (min_length > corpus_length)
                    )
                    corpus_score = tl.where(better, score, corpus_score)
                    corpus_length = tl.where(better, min_length, corpus_length)
                    corpus_draft = tl.where(better, chain, corpus_draft)
                    corpus_drafts = tl.where(better, chain_drafts, corpus_drafts)
        # Own history wins ties: its occurrence belongs to this request.
        use_corpus = corpus_length > own_length
        tokens = tl.where(use_corpus, corpus_draft, tokens)
        best_length = tl.maximum(best_length, corpus_length)
        source = tl.where(use_corpus, 1, source)
        drafts = tl.where(use_corpus, corpus_drafts, drafts)

        # A request that ended this round goes into the corpus once: its
        # response and the few prompt tokens before it.
        stopped = tl.load(stopped_ptr + slot, mask=live, other=0) != 0
        done = tl.load(ingested_ptr + slot, mask=live, other=1) != 0
        ingest = live & stopped & ~done
        response = tl.load(response_start_ptr + slot, mask=live, other=0)
        ingest_start = tl.minimum(response - INGEST_CONTEXT, length)
        ingest_start = tl.maximum(tl.maximum(ingest_start, 0), length - CORPUS_TOKENS)
        ingest_length = tl.where(ingest, length - ingest_start, 0)
        tl.store(ingested_ptr + slot, 1, mask=ingest)

    tl.store(ingest_starts_ptr + row, ingest_start)
    tl.store(ingest_lengths_ptr + row, ingest_length)
    tokens = tl.where(columns == 0, newest, tokens)
    tokens = tl.where(live, tokens, 0)
    tl.store(
        window_ptr + row * DRAFT_WIDTH + columns, tokens, mask=columns < DRAFT_WIDTH
    )
    tl.store(match_lengths_ptr + row, best_length)
    tl.store(sources_ptr + row, source.to(tl.int8))
    tl.store(draft_lengths_ptr + row, tl.where(live, drafts, 0))


@triton.jit(do_not_specialize=["history_stride", "padding_index"])
def _suffix_ingest_kernel(
    slots_ptr,
    history_ptr,
    ingest_starts_ptr,
    ingest_lengths_ptr,
    corpus_ptr,
    index_ptr,
    counts_ptr,
    history_stride,
    padding_index,
    CORPUS_TOKENS: tl.constexpr,
    NUM_BUCKETS: tl.constexpr,
    WAYS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row)
    count = tl.load(ingest_lengths_ptr + row)
    count = tl.where(slot != padding_index, count, 0)
    # Each row's ring span starts after every earlier row's, in row order,
    # and each ingested row is the next document.
    earlier = tl.zeros([ROW_BLOCK], tl.int64)
    earlier_docs = tl.zeros([ROW_BLOCK], tl.int64)
    for first in range(0, row, ROW_BLOCK):
        rows = first + tl.arange(0, ROW_BLOCK)
        lengths = tl.load(ingest_lengths_ptr + rows, mask=rows < row, other=0)
        # A document's span ends with one separator position.
        earlier += lengths.to(tl.int64) + (lengths > 0).to(tl.int64)
        earlier_docs += (lengths > 0).to(tl.int64)
    prefix = tl.sum(earlier, axis=0)
    document = tl.load(counts_ptr + 1) + tl.sum(earlier_docs, axis=0)
    # One way per recent document: a long response cannot evict the others.
    way = document & (WAYS - 1)
    # A round finishing more tokens than the ring holds keeps the earlier rows.
    count = tl.where(prefix + count + 1 <= CORPUS_TOKENS, count, 0)
    base = tl.load(counts_ptr) + prefix
    begin = tl.load(ingest_starts_ptr + row)
    row_base = history_ptr + slot * history_stride
    # The separator after the document: no match or continuation crosses it.
    tl.store(corpus_ptr + ((base + count) & (CORPUS_TOKENS - 1)), -1, mask=count > 0)
    for offset in range(0, count, BLOCK):
        index = offset + tl.arange(0, BLOCK)
        mask = index < count
        source = begin + index
        t0 = tl.load(row_base + source, mask=mask, other=0)
        t1 = tl.load(row_base + source - 1, mask=mask & (source >= 1), other=0)
        t2 = tl.load(row_base + source - 2, mask=mask & (source >= 2), other=0)
        t3 = tl.load(row_base + source - 3, mask=mask & (source >= 3), other=0)
        position = base + index
        tl.store(corpus_ptr + (position & (CORPUS_TOKENS - 1)), t0, mask=mask)
        four, two = _ngram_buckets(t3, t2, t1, t0, NUM_BUCKETS)
        # Later documents have larger positions: the newest occurrence of the
        # newest document wins each way, whatever order programs run in.
        tl.atomic_max(
            index_ptr + four * WAYS + way, position, mask=mask & (source >= 3)
        )
        tl.atomic_max(
            index_ptr + (NUM_BUCKETS + two) * WAYS + way,
            position,
            mask=mask & (source >= 1),
        )


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@register_kernel(
    "sampling",
    "suffix_append_history",
    name="triton_suffix_append_history",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_suffix_append_history(
    slots,
    valid_cache_lengths,
    input_ids,
    input_start_offsets,
    input_lengths,
    output_tokens,
    accept_lengths,
    history,
    history_lengths,
    best_keys,
    response_start,
    ingested,
    num_extends,
    num_prefill_outputs,
    decode_width,
    padding_index,
) -> None:
    """Arguments and semantics follow ``suffix_append_history``."""
    _suffix_append_history_kernel[(slots.shape[0],)](
        slots,
        valid_cache_lengths,
        input_ids,
        input_start_offsets,
        input_lengths,
        # A batch without sampled tokens still needs a valid pointer.
        output_tokens if output_tokens.numel() else accept_lengths,
        accept_lengths,
        history,
        history_lengths,
        best_keys,
        response_start,
        ingested,
        history.stride(0),
        history.shape[1],
        num_extends,
        num_prefill_outputs,
        padding_index,
        DECODE_WIDTH=decode_width,
        WIDTH_PAD=max(2, triton.next_power_of_2(decode_width)),
        BLOCK=_BLOCK,
        num_warps=4,
    )


@register_kernel(
    "sampling",
    "suffix_match_history",
    name="triton_suffix_match_history",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_suffix_match_history(
    slots, history, history_lengths, best_keys, max_depth, padding_index
) -> None:
    """Arguments and semantics follow ``suffix_match_history``."""
    batch_size = slots.shape[0]
    # Enough programs to fill the GPU twice over; a captured batch size
    # always gets the same split count.
    splits = max(
        1,
        min(
            _MAX_SPLITS, triton.cdiv(2 * _num_sms(slots.device.index or 0), batch_size)
        ),
    )
    _suffix_match_history_kernel[(batch_size, splits)](
        slots,
        history,
        history_lengths,
        best_keys,
        history.stride(0),
        padding_index,
        splits,
        MAX_DEPTH=max_depth,
        BLOCK=_BLOCK,
        num_warps=4,
    )


@register_kernel(
    "sampling",
    "suffix_propose",
    name="triton_suffix_propose",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_suffix_propose(
    slots,
    history,
    history_lengths,
    best_keys,
    corpus_tokens,
    corpus_index,
    corpus_counts,
    stopped,
    response_start,
    ingested,
    window,
    match_lengths,
    sources,
    draft_lengths,
    ingest_starts,
    ingest_lengths,
    max_depth,
    ingest_context,
    padding_index,
) -> None:
    """Arguments and semantics follow ``suffix_propose``."""
    corpus_size = corpus_tokens.shape[0]
    width = window.shape[1]
    _suffix_propose_kernel[(slots.shape[0],)](
        slots,
        history,
        history_lengths,
        best_keys,
        # Without a corpus the pointers are never read; keep them valid.
        corpus_tokens if corpus_size else history_lengths,
        corpus_index if corpus_size else best_keys,
        corpus_counts if corpus_size else best_keys,
        stopped,
        response_start,
        ingested,
        window,
        match_lengths,
        sources,
        draft_lengths,
        ingest_starts,
        ingest_lengths,
        history.stride(0),
        padding_index,
        DRAFT_WIDTH=width,
        WIDTH_PAD=max(2, triton.next_power_of_2(width)),
        MAX_DEPTH=max_depth,
        CORPUS_TOKENS=corpus_size,
        NUM_BUCKETS=corpus_index.shape[1] if corpus_size else 1,
        WAYS=corpus_index.shape[2] if corpus_size else 1,
        INGEST_CONTEXT=ingest_context,
        num_warps=1,
    )


@register_kernel(
    "sampling",
    "suffix_ingest",
    name="triton_suffix_ingest",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_suffix_ingest(
    slots,
    history,
    ingest_starts,
    ingest_lengths,
    corpus_tokens,
    corpus_index,
    corpus_counts,
    padding_index,
) -> None:
    """Arguments and semantics follow ``suffix_ingest``."""
    _suffix_ingest_kernel[(slots.shape[0],)](
        slots,
        history,
        ingest_starts,
        ingest_lengths,
        corpus_tokens,
        corpus_index,
        corpus_counts,
        history.stride(0),
        padding_index,
        CORPUS_TOKENS=corpus_tokens.shape[0],
        NUM_BUCKETS=corpus_index.shape[1],
        WAYS=corpus_index.shape[2],
        BLOCK=_BLOCK,
        ROW_BLOCK=_ROW_BLOCK,
        num_warps=4,
    )
    # Every program has read the counts; advance them past this round (each
    # document and its separator).
    documents = (ingest_lengths > 0).sum()
    corpus_counts[0].add_(ingest_lengths.sum() + documents)
    corpus_counts[1].add_(documents)
