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

"""Model-free suffix-decoding drafts on the device.

A round runs the four ops in order:

1. ``suffix_append_history`` appends the round's committed tokens to each
   request's history row, ending at the token the next round verifies first.
2. ``suffix_match_history`` finds, per row, the earlier occurrence of the
   history's longest suffix (at most ``max_depth`` tokens, newest on ties).
3. ``suffix_propose`` probes the cross-request corpus (a token ring indexed
   by the hashes of the last 4 and the last 2 tokens), keeps the longer of
   the two matches, writes the draft window, and plans the corpus ingest of
   the requests that ended this round.
4. ``suffix_ingest`` copies those requests' responses into the ring and
   indexes them.

Each op dispatches through the registry (family ``sampling``); on a device
without the Triton build the scalar reference in ``reference.py`` runs instead.
"""

from __future__ import annotations

import tokenspeed_kernel.ops.sampling.suffix.triton  # noqa: F401
import torch
from tokenspeed_kernel.ops.sampling.suffix.reference import (
    torch_suffix_append_history,
    torch_suffix_ingest,
    torch_suffix_match_history,
    torch_suffix_propose,
)
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "SUFFIX_INDEX_WAYS",
    "SUFFIX_SOURCES",
    "suffix_append_history",
    "suffix_corpus_index",
    "suffix_ingest",
    "suffix_match_history",
    "suffix_propose",
]

#: What ``suffix_propose`` drafted from, by its ``sources`` code.
SUFFIX_SOURCES = ("own history", "corpus", "no match")

#: Occurrences each index bucket keeps: the newest of each of the last
#: ``SUFFIX_INDEX_WAYS`` documents mapped to it (``document % ways``).
SUFFIX_INDEX_WAYS = 8


def _on_device(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda


def _kernel(op: str, slots: torch.Tensor):
    return select_kernel(
        "sampling", op, format_signature(slots=dense_tensor_format(slots.dtype))
    )


def _check_slots(slots: torch.Tensor) -> None:
    if slots.ndim != 1 or slots.dtype != torch.int64 or not slots.is_contiguous():
        raise ValueError("slots must be a contiguous 1D int64 tensor")


def _check_history(history: torch.Tensor) -> None:
    if history.ndim != 2 or history.dtype != torch.int32 or history.stride(1) != 1:
        raise ValueError("history must be a row-major [pool, capacity] int32 tensor")


def suffix_corpus_index(corpus_tokens: int, device) -> torch.Tensor:
    """An empty corpus index sized for a ring of ``corpus_tokens`` tokens.

    Args:
        corpus_tokens: Ring size, a power of two of at least 1024.
        device: Where the index lives.

    Returns:
        ``[2, corpus_tokens // 8, SUFFIX_INDEX_WAYS]`` int64, all -1 (empty):
        table 0 keys the last 4 tokens, table 1 the last 2, each entry the
        ring position of an n-gram's newest token.
    """
    if corpus_tokens < 1024 or corpus_tokens & (corpus_tokens - 1):
        raise ValueError(
            f"the suffix corpus must hold a power of two of at least 1024 tokens, "
            f"got {corpus_tokens}"
        )
    return torch.full(
        (2, corpus_tokens // 8, SUFFIX_INDEX_WAYS), -1, dtype=torch.int64, device=device
    )


def suffix_append_history(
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
    *,
    num_extends: int,
    num_prefill_outputs: int,
    decode_width: int,
    padding_index: int,
) -> None:
    """Append one forward's committed tokens to each request's history row.

    Row ``slot`` holds the request's tokens in ``[0, valid_cache_lengths[slot])``
    before the call. An extend row appends its chunk's inputs and, when the
    chunk completes the prompt, its sampled token; a decode row appends its
    verified input token and its accepted outputs. Positions past the
    history capacity are dropped.

    Args:
        slots: ``[bs]`` int64 slot per row; ``padding_index`` marks padding.
        valid_cache_lengths: ``[pool]`` int32 committed length before the
            forward (an extend row's prefix).
        input_ids: ``[tokens]`` int32 forward inputs.
        input_start_offsets: ``[bs + 1]`` int32 packed offset of each row's
            inputs.
        input_lengths: ``[bs]`` int32 inputs per row (read for extends).
        output_tokens: int32 sampled tokens, one per completing prefill then
            ``decode_width`` per decode row.
        accept_lengths: ``[bs]`` int32 accepted outputs (read for decodes).
        history: ``[pool, capacity]`` int32 history rows, written.
        history_lengths: ``[bs]`` int32 out: each row's history length after
            the append, 0 for padding.
        best_keys: ``[bs]`` int64 out: reset to -1 for ``suffix_match_history``.
        response_start: ``[pool]`` int32: an extend row records where its
            response starts.
        ingested: ``[pool]`` int8: an extend row clears it (a new request
            has not been added to the corpus).
        num_extends: Leading rows that are extends.
        num_prefill_outputs: Leading extend rows that sampled a token.
        decode_width: Output tokens per decode row.
        padding_index: Slot value of a padding row.
    """
    _check_slots(slots)
    _check_history(history)
    args = (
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
    )
    if slots.shape[0] == 0:
        return
    if not _on_device(slots):
        torch_suffix_append_history(*args)
        return
    _kernel("suffix_append_history", slots)(*args)


def suffix_match_history(
    slots: torch.Tensor,
    history: torch.Tensor,
    history_lengths: torch.Tensor,
    best_keys: torch.Tensor,
    *,
    max_depth: int,
    padding_index: int,
) -> None:
    """Find each row's longest earlier occurrence of its history's suffix.

    For every end position ``e`` before the newest token, the match length
    is the number of consecutive tokens ``history[e - j] == history[n - 1 - j]``
    from ``j = 0``, at most ``max_depth``. The best is the longest match,
    the newest ``e`` among equals.

    Args:
        slots: ``[bs]`` int64 slot per row.
        history: ``[pool, capacity]`` int32 history rows.
        history_lengths: ``[bs]`` int32 history length ``n`` of each row.
        best_keys: ``[bs]`` int64, -1 on entry; out: ``length << 32 | e`` of
            the best match, -1 when no earlier token equals the newest.
        max_depth: Longest suffix compared (a compile-time constant).
        padding_index: Slot value of a padding row.
    """
    _check_slots(slots)
    _check_history(history)
    if slots.shape[0] == 0:
        return
    if not _on_device(slots):
        torch_suffix_match_history(
            slots, history, history_lengths, best_keys, max_depth, padding_index
        )
        return
    _kernel("suffix_match_history", slots)(
        slots, history, history_lengths, best_keys, max_depth, padding_index
    )


def suffix_propose(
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
    *,
    max_depth: int,
    ingest_context: int,
    padding_index: int,
) -> None:
    """Write each row's next verify window and plan the corpus ingest.

    Column 0 is the history's newest token. The drafts continue the longer
    of the own-history match and the best corpus match of at least 2
    tokens (own history on ties): an own-history continuation past the newest token repeats with
    the match's period; without any match every draft is the newest token.

    Args:
        slots: ``[bs]`` int64 slot per row.
        history: ``[pool, capacity]`` int32 history rows.
        history_lengths: ``[bs]`` int32 history length of each row.
        best_keys: ``[bs]`` int64 own-history matches (``suffix_match_history``).
        corpus_tokens: ``[C]`` int32 token ring; ``C == 0`` disables the
            corpus.
        corpus_index: ``suffix_corpus_index(C)`` buckets of ring positions.
        corpus_counts: ``[2]`` int64: ring positions written so far, then
            documents ingested so far.
        stopped: ``[pool]`` bool: the request ended on the device.
        response_start: ``[pool]`` int32 history position of each response.
        ingested: ``[pool]`` int8: set for every row this call plans to ingest.
        window: ``[bs, width]`` int32 out: the next verify window.
        match_lengths: ``[bs]`` int32 out: the chosen match's length.
        sources: ``[bs]`` int8 out: what the drafts follow, an index into
            ``SUFFIX_SOURCES`` (padding rows: no match).
        draft_lengths: ``[bs]`` int32 out: how many leading drafts follow
            the match; the rest of the window is filler. An own-history
            continuation ends at the newest token (its period repeats are
            filler); a corpus chain ends where no occurrence continues (a
            document separator or the ring cursor); no match has none.
        ingest_starts: ``[bs]`` int32 out: first history position to ingest.
        ingest_lengths: ``[bs]`` int32 out: tokens to ingest, 0 for none.
        max_depth: Longest suffix compared (a compile-time constant).
        ingest_context: Prompt tokens ingested before each response.
        padding_index: Slot value of a padding row.
    """
    _check_slots(slots)
    _check_history(history)
    if corpus_tokens.numel():
        if corpus_counts.shape != (2,) or corpus_counts.dtype != torch.int64:
            raise ValueError("corpus_counts must be a [2] int64 tensor")
        if corpus_index.shape != (2, corpus_tokens.shape[0] // 8, SUFFIX_INDEX_WAYS):
            raise ValueError("corpus_index must come from suffix_corpus_index")
    if window.ndim != 2 or not window.is_contiguous() or window.shape[1] < 2:
        raise ValueError("window must be a contiguous [bs, width >= 2] tensor")
    args = (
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
    )
    if slots.shape[0] == 0:
        return
    if not _on_device(slots):
        torch_suffix_propose(*args)
        return
    _kernel("suffix_propose", slots)(*args)


def suffix_ingest(
    slots: torch.Tensor,
    history: torch.Tensor,
    ingest_starts: torch.Tensor,
    ingest_lengths: torch.Tensor,
    corpus_tokens: torch.Tensor,
    corpus_index: torch.Tensor,
    corpus_counts: torch.Tensor,
    *,
    padding_index: int,
) -> None:
    """Copy the planned history spans into the corpus ring and index them.

    Rows take consecutive ring spans in row order from ``corpus_counts[0]``,
    each a document followed by one separator position (-1) that no match
    or continuation crosses; ``corpus_counts[0]`` then advances past every
    planned span and separator, and each planned row is the next document.
    A row whose span and separator would end past one ring length from the
    cursor is skipped. Each copied token is indexed under the n-grams ending
    at it, in the way ``document % ways`` of its bucket, keeping the newest
    position there.

    Args:
        slots: ``[bs]`` int64 slot per row.
        history: ``[pool, capacity]`` int32 history rows.
        ingest_starts: ``[bs]`` int32 first history position of each span.
        ingest_lengths: ``[bs]`` int32 span lengths (``suffix_propose``).
        corpus_tokens: ``[C]`` int32 token ring, written.
        corpus_index: ``suffix_corpus_index(C)``, updated.
        corpus_counts: ``[2]`` int64 (``suffix_propose``), advanced.
        padding_index: Slot value of a padding row.
    """
    _check_slots(slots)
    _check_history(history)
    if slots.shape[0] == 0 or corpus_tokens.numel() == 0:
        return
    args = (
        slots,
        history,
        ingest_starts,
        ingest_lengths,
        corpus_tokens,
        corpus_index,
        corpus_counts,
        padding_index,
    )
    if not _on_device(slots):
        torch_suffix_ingest(*args)
        return
    _kernel("suffix_ingest", slots)(*args)
