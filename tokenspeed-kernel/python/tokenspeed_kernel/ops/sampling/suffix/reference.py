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

"""Scalar PyTorch reference of the suffix-decoding ops.

Used on devices without the Triton build (the CPU unit tests) and as the
parity reference of the kernels. Every function follows the contract its
public wrapper in ``tokenspeed_kernel.ops.sampling.suffix`` documents.
"""

from __future__ import annotations

import torch

__all__ = [
    "ngram_bucket",
    "torch_suffix_append_history",
    "torch_suffix_ingest",
    "torch_suffix_match_history",
    "torch_suffix_propose",
]

# Hash of the last 2 and the last 4 tokens. Every step keeps the value below
# 2**31 before multiplying, so no step overflows int64 (the Triton build
# computes the same values in int64).
HASH_SEED = 0x2545F491
HASH_MULTIPLIER = 48271
HASH_MODULUS = 0x7FFFFFFF
# Index tables: table 0 keys the last 4 tokens, table 1 the last 2.
HASH_ORDERS = (4, 2)


def ngram_bucket(tokens: list[int], num_buckets: int) -> int:
    """Bucket of the n-gram ``tokens`` (oldest first) in a table of
    ``num_buckets`` (a power of two) buckets."""
    value = HASH_SEED
    for token in tokens:
        value = ((value ^ token) & HASH_MODULUS) * HASH_MULTIPLIER % HASH_MODULUS
    return (value ^ (value >> 13)) & (num_buckets - 1)


def torch_suffix_append_history(
    slots: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    input_ids: torch.Tensor,
    input_start_offsets: torch.Tensor,
    input_lengths: torch.Tensor,
    output_tokens: torch.Tensor,
    accept_lengths: torch.Tensor,
    history: torch.Tensor,
    history_lengths: torch.Tensor,
    best_keys: torch.Tensor,
    response_start: torch.Tensor,
    ingested: torch.Tensor,
    num_extends: int,
    num_prefill_outputs: int,
    decode_width: int,
    padding_index: int,
) -> None:
    capacity = history.shape[1]
    for row in range(slots.shape[0]):
        best_keys[row] = -1
        slot = int(slots[row])
        if slot == padding_index:
            history_lengths[row] = 0
            continue
        frontier = int(valid_cache_lengths[slot])
        start = int(input_start_offsets[row])
        if row < num_extends:
            count = int(input_lengths[row])
            tokens = input_ids[start : start + count].tolist()
            if row < num_prefill_outputs:
                tokens.append(int(output_tokens[row]))
            response_start[slot] = frontier + count
            ingested[slot] = 0
        else:
            accepted = int(accept_lengths[row])
            first = num_prefill_outputs + (row - num_extends) * decode_width
            tokens = [int(input_ids[start])]
            tokens += output_tokens[first : first + accepted].tolist()
        for offset, token in enumerate(tokens):
            if frontier + offset < capacity:
                history[slot, frontier + offset] = token
        history_lengths[row] = min(frontier + len(tokens), capacity)


def _match_length(source: list[int], end: int, pattern: list[int]) -> int:
    """Consecutive tokens ``source[end - j] == pattern[j]`` from ``j = 0``."""
    length = 0
    for j, token in enumerate(pattern):
        position = end - j
        if position < 0 or source[position] != token:
            break
        length += 1
    return length


def torch_suffix_match_history(
    slots: torch.Tensor,
    history: torch.Tensor,
    history_lengths: torch.Tensor,
    best_keys: torch.Tensor,
    max_depth: int,
    padding_index: int,
) -> None:
    for row in range(slots.shape[0]):
        slot = int(slots[row])
        length = int(history_lengths[row])
        if slot == padding_index or length < 2:
            continue
        tokens = history[slot, :length].tolist()
        pattern = tokens[::-1][:max_depth]
        best = int(best_keys[row])
        for end in range(length - 1):
            match = _match_length(tokens, end, pattern)
            if match:
                best = max(best, (match << 32) | end)
        best_keys[row] = best


def _vote(
    corpus: list[int], cursor: int, entries: list[int], steps: int, filler: int
) -> tuple[int, list[int], int]:
    """The draft the occurrences ``entries`` vote for, its score and how many
    of its tokens are real (the rest is ``filler``).

    Step by step, the occurrences agreeing with the draft so far vote for
    their next token; the most votes win, the newest occurrence on ties. The
    score is the chain's summed path probability (each step's winning votes
    over the occurrences voting at the first step) in 1/65536 units.
    """
    corpus_size = len(corpus)
    agreeing = list(entries)
    votes_total, chain = 0, []
    first_voters = 0
    drafts = steps
    for step in range(steps):
        following = {
            e: corpus[(e + 1 + step) % corpus_size]
            for e in agreeing
            if e + 1 + step < cursor and corpus[(e + 1 + step) % corpus_size] >= 0
        }
        if not following:
            chain += [filler] * (steps - step)
            drafts = step
            break
        votes = {
            e: sum(t == tok for t in following.values()) for e, tok in following.items()
        }
        top = max(votes.values())
        winner = max(e for e, v in votes.items() if v == top)
        choice = following[winner]
        votes_total += top
        first_voters = first_voters or len(following)
        chain.append(choice)
        agreeing = [e for e, tok in following.items() if tok == choice]
    return votes_total * 65536 // max(first_voters, 1), chain, drafts


def torch_suffix_propose(
    slots: torch.Tensor,
    history: torch.Tensor,
    history_lengths: torch.Tensor,
    best_keys: torch.Tensor,
    corpus_tokens: torch.Tensor,
    corpus_index: torch.Tensor,
    corpus_counts: torch.Tensor,
    stopped: torch.Tensor,
    response_start: torch.Tensor,
    ingested: torch.Tensor,
    window: torch.Tensor,
    match_lengths: torch.Tensor,
    sources: torch.Tensor,
    draft_lengths: torch.Tensor,
    ingest_starts: torch.Tensor,
    ingest_lengths: torch.Tensor,
    max_depth: int,
    ingest_context: int,
    padding_index: int,
) -> None:
    corpus_size = corpus_tokens.shape[0]
    width = window.shape[1]
    cursor = int(corpus_counts[0]) if corpus_size else 0
    oldest = cursor - corpus_size
    corpus = corpus_tokens.tolist() if corpus_size else []
    for row in range(slots.shape[0]):
        slot = int(slots[row])
        length = int(history_lengths[row])
        ingest_starts[row] = 0
        ingest_lengths[row] = 0
        if slot == padding_index:
            window[row] = 0
            match_lengths[row] = 0
            sources[row] = 2
            draft_lengths[row] = 0
            continue
        tokens = history[slot, :length].tolist()
        last = tokens[-1] if tokens else 0
        draft = [last] * (width - 1)
        key = int(best_keys[row])
        own_length = key >> 32 if key >= 0 else 0
        if own_length:
            start = (key & 0x7FFFFFFF) + 1
            period = length - start
            draft = [tokens[start + step % period] for step in range(width - 1)]
            # The history's continuation; the period repeats past it are filler.
            drafts = min(period, width - 1)
        else:
            drafts = 0
        best_length = own_length
        source = 0 if own_length else 2
        if corpus_size:
            pattern = tokens[::-1][:max_depth]
            # (entry, match length) of every distinct verified occurrence.
            candidates: dict[int, int] = {}
            for table, order in enumerate(HASH_ORDERS):
                if length < order:
                    continue
                bucket = ngram_bucket(tokens[-order:], corpus_index.shape[1])
                for entry in corpus_index[table, bucket].tolist():
                    if entry < 0 or entry < oldest or entry + 1 >= cursor:
                        continue
                    match = 0
                    for j, token in enumerate(pattern):
                        position = entry - j
                        if position < max(oldest, 0):
                            break
                        if corpus[position % corpus_size] != token:
                            break
                        match += 1
                    if match >= 2:
                        candidates.setdefault(entry, match)
            corpus_length, corpus_score, corpus_draft = 0, -1, draft
            corpus_drafts = 0
            for min_length in sorted(set(candidates.values())):
                score, chain, chain_drafts = _vote(
                    corpus,
                    cursor,
                    [e for e, m in candidates.items() if m >= min_length],
                    width - 1,
                    last,
                )
                if (score, min_length) > (corpus_score, corpus_length):
                    corpus_length, corpus_score, corpus_draft = min_length, score, chain
                    corpus_drafts = chain_drafts
            if corpus_length > own_length:
                draft = corpus_draft
                drafts = corpus_drafts
                source = 1
            best_length = max(best_length, corpus_length)
            begin = min(int(response_start[slot]) - ingest_context, length)
            begin = max(begin, 0, length - corpus_size)
            ingest_starts[row] = begin
            if bool(stopped[slot]) and not bool(ingested[slot]):
                ingest_lengths[row] = length - begin
                ingested[slot] = 1
        window[row, 0] = last
        window[row, 1:] = torch.tensor(draft, dtype=window.dtype)
        match_lengths[row] = best_length
        sources[row] = source
        draft_lengths[row] = drafts


def torch_suffix_ingest(
    slots: torch.Tensor,
    history: torch.Tensor,
    ingest_starts: torch.Tensor,
    ingest_lengths: torch.Tensor,
    corpus_tokens: torch.Tensor,
    corpus_index: torch.Tensor,
    corpus_counts: torch.Tensor,
    padding_index: int,
) -> None:
    corpus_size = corpus_tokens.shape[0]
    num_buckets, ways = corpus_index.shape[1], corpus_index.shape[2]
    cursor, documents = int(corpus_counts[0]), int(corpus_counts[1])
    prefix = 0
    for row in range(slots.shape[0]):
        count = int(ingest_lengths[row])
        slot = int(slots[row])
        row_prefix = prefix
        # Each document is followed by one separator position.
        prefix += count + (count > 0)
        way = documents % ways
        documents += count > 0
        if count == 0 or slot == padding_index or row_prefix + count + 1 > corpus_size:
            continue
        begin = int(ingest_starts[row])
        tokens = history[slot].tolist()
        corpus_tokens[(cursor + row_prefix + count) % corpus_size] = -1
        for i in range(count):
            position = cursor + row_prefix + i
            source = begin + i
            corpus_tokens[position % corpus_size] = tokens[source]
            for table, order in enumerate(HASH_ORDERS):
                if source < order - 1:
                    continue
                bucket = ngram_bucket(
                    tokens[source - order + 1 : source + 1], num_buckets
                )
                corpus_index[table, bucket, way] = max(
                    int(corpus_index[table, bucket, way]), position
                )
    corpus_counts[0] += prefix
    corpus_counts[1] = documents
