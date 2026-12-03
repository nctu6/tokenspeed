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

"""Suffix-decoding drafts: history append, suffix match, corpus ingest."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import torch
from tokenspeed_kernel.ops.sampling.suffix import (
    suffix_append_history,
    suffix_corpus_index,
    suffix_ingest,
    suffix_match_history,
    suffix_propose,
)
from tokenspeed_kernel.ops.sampling.suffix.triton import (
    _suffix_append_history_kernel,
    _suffix_ingest_kernel,
    _suffix_match_history_kernel,
    _suffix_propose_kernel,
)
from utils import assert_no_triton_compile

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the kernels run on CUDA"
)

POOL = 8
PADDING = POOL - 1
WIDTH = 5
DEPTH = 6
CAPACITY = 256


@dataclass
class Suffix:
    """One drafter's state, laid out as SuffixDrafter allocates it."""

    device: str
    corpus_tokens: int
    max_bs: int = 8
    history: torch.Tensor = field(init=False)
    valid: torch.Tensor = field(init=False)
    stopped: torch.Tensor = field(init=False)
    response_start: torch.Tensor = field(init=False)
    ingested: torch.Tensor = field(init=False)
    corpus: torch.Tensor = field(init=False)
    index: torch.Tensor = field(init=False)
    cursor: torch.Tensor = field(init=False)
    rows: dict[str, torch.Tensor] = field(init=False)

    def __post_init__(self) -> None:
        device = self.device
        self.history = torch.zeros((POOL, CAPACITY), dtype=torch.int32, device=device)
        self.valid = torch.zeros(POOL, dtype=torch.int32, device=device)
        self.stopped = torch.zeros(POOL, dtype=torch.bool, device=device)
        self.response_start = torch.zeros(POOL, dtype=torch.int32, device=device)
        self.ingested = torch.ones(POOL, dtype=torch.int8, device=device)
        self.corpus = torch.zeros(self.corpus_tokens, dtype=torch.int32, device=device)
        self.index = (
            suffix_corpus_index(self.corpus_tokens, device)
            if self.corpus_tokens
            else torch.empty((2, 0, 1), dtype=torch.int64, device=device)
        )
        self.cursor = torch.zeros(2, dtype=torch.int64, device=device)
        n = self.max_bs
        self.rows = {
            "lengths": torch.zeros(n, dtype=torch.int32, device=device),
            "keys": torch.zeros(n, dtype=torch.int64, device=device),
            "window": torch.zeros((n, WIDTH), dtype=torch.int32, device=device),
            "match": torch.zeros(n, dtype=torch.int32, device=device),
            "sources": torch.zeros(n, dtype=torch.int8, device=device),
            "drafts": torch.zeros(n, dtype=torch.int32, device=device),
            "ingest_starts": torch.zeros(n, dtype=torch.int32, device=device),
            "ingest_lengths": torch.zeros(n, dtype=torch.int32, device=device),
        }

    def state(self) -> list[torch.Tensor]:
        return [
            self.history,
            self.response_start,
            self.ingested,
            self.corpus,
            self.index,
            self.cursor,
            *self.rows.values(),
        ]

    def round(
        self,
        slots: list[int],
        inputs: list[list[int]],
        outputs: list[int],
        accepts: list[int],
        *,
        num_extends: int,
        num_prefill_outputs: int,
    ) -> torch.Tensor:
        """Run one round; ``inputs`` per row, ``outputs`` packed as the
        sampler packs them. Advances ``valid`` as the executor does."""
        device = self.device
        bs = len(slots)
        slot_t = torch.tensor(slots, dtype=torch.int64, device=device)
        lengths = [len(row) for row in inputs]
        offsets = [0]
        for n in lengths:
            offsets.append(offsets[-1] + n)
        flat = [t for row in inputs for t in row]
        input_ids = torch.tensor(flat or [0], dtype=torch.int32, device=device)
        rows = {name: tensor[:bs] for name, tensor in self.rows.items()}
        suffix_append_history(
            slot_t,
            self.valid,
            input_ids,
            torch.tensor(offsets, dtype=torch.int32, device=device),
            torch.tensor(lengths, dtype=torch.int32, device=device),
            torch.tensor(outputs, dtype=torch.int32, device=device),
            torch.tensor(accepts, dtype=torch.int32, device=device),
            self.history,
            rows["lengths"],
            rows["keys"],
            self.response_start,
            self.ingested,
            num_extends=num_extends,
            num_prefill_outputs=num_prefill_outputs,
            decode_width=WIDTH,
            padding_index=PADDING,
        )
        suffix_match_history(
            slot_t,
            self.history,
            rows["lengths"],
            rows["keys"],
            max_depth=DEPTH,
            padding_index=PADDING,
        )
        suffix_propose(
            slot_t,
            self.history,
            rows["lengths"],
            rows["keys"],
            self.corpus,
            self.index,
            self.cursor,
            self.stopped,
            self.response_start,
            self.ingested,
            rows["window"],
            rows["match"],
            rows["sources"],
            rows["drafts"],
            rows["ingest_starts"],
            rows["ingest_lengths"],
            max_depth=DEPTH,
            ingest_context=2,
            padding_index=PADDING,
        )
        suffix_ingest(
            slot_t,
            self.history,
            rows["ingest_starts"],
            rows["ingest_lengths"],
            self.corpus,
            self.index,
            self.cursor,
            padding_index=PADDING,
        )
        for row, slot in enumerate(slots):
            if slot == PADDING:
                continue
            self.valid[slot] += lengths[row] if row < num_extends else accepts[row]
        return rows["window"].clone()


def _prefill(suffix: Suffix, slot: int, prompt: list[int], sampled: int):
    suffix.valid[slot] = 0
    suffix.stopped[slot] = False
    return suffix.round(
        [slot], [prompt], [sampled], [0], num_extends=1, num_prefill_outputs=1
    )


def _decode(suffix: Suffix, slot: int, window: list[int], accepted: list[int]):
    outputs = accepted + [0] * (WIDTH - len(accepted))
    return suffix.round(
        [slot], [window], outputs, [len(accepted)], num_extends=0, num_prefill_outputs=0
    )


def test_history_holds_prompt_and_accepted_tokens():
    suffix = Suffix("cpu", corpus_tokens=0)
    _prefill(suffix, 2, [10, 11, 12], 13)
    assert suffix.history[2, :4].tolist() == [10, 11, 12, 13]
    assert suffix.rows["lengths"][0] == 4
    assert suffix.response_start[2] == 3
    assert suffix.ingested[2] == 0
    # The verify window starts with 13; two drafts and the bonus are accepted.
    _decode(suffix, 2, [13, 14, 15, 0, 0], [14, 15, 16])
    assert suffix.history[2, :7].tolist() == [10, 11, 12, 13, 14, 15, 16]
    assert suffix.rows["lengths"][0] == 7


def test_drafts_continue_the_longest_newest_earlier_match():
    suffix = Suffix("cpu", corpus_tokens=0)
    # "5 6 7" occurs twice before the end; the newest one is followed by 9.
    window = _prefill(suffix, 1, [5, 6, 7, 8, 1, 5, 6, 7, 9, 2, 3, 6], 7)
    assert window[0].tolist() == [7, 9, 2, 3, 6]
    assert suffix.rows["sources"][0] == 0
    # The continuation holds 5 tokens: the whole window is real.
    assert suffix.rows["drafts"][0] == 4
    key = int(suffix.rows["keys"][0])
    assert key >> 32 == 2  # "6 7"
    assert key & 0xFFFFFFFF == 7


def test_a_loop_continues_with_its_period():
    suffix = Suffix("cpu", corpus_tokens=0)
    window = _prefill(suffix, 0, [1, 2, 3, 1, 2], 3)
    # The newest "1 2 3" ends at 2; past the end the loop repeats.
    assert window[0].tolist() == [3, 1, 2, 3, 1]
    # The history holds one period (1 2 3); the repeat after it is filler.
    assert suffix.rows["drafts"][0] == 3


def test_a_continuation_shorter_than_the_window_is_padded_with_filler():
    suffix = Suffix("cpu", corpus_tokens=0)
    # The earlier "5 6" is followed by 3 tokens (7 5 6). The match spans
    # less than that period, so the repeat after them is filler.
    window = _prefill(suffix, 0, [9, 5, 6, 7, 5], 6)
    assert window[0].tolist() == [6, 7, 5, 6, 7]
    assert suffix.rows["drafts"][0] == 3


def test_no_match_repeats_the_newest_token():
    suffix = Suffix("cpu", corpus_tokens=0)
    window = _prefill(suffix, 0, [1, 2, 3], 4)
    assert window[0].tolist() == [4, 4, 4, 4, 4]
    assert suffix.rows["match"][0] == 0
    assert suffix.rows["sources"][0] == 2
    assert suffix.rows["drafts"][0] == 0


def test_a_finished_response_drafts_for_the_next_request():
    suffix = Suffix("cpu", corpus_tokens=1024)
    _prefill(suffix, 1, [40, 41, 42], 50)
    _decode(suffix, 1, [50, 0, 0, 0, 0], [51, 52])
    # The request stops this round (its EOS 99 accepted).
    suffix.stopped[1] = True
    _decode(suffix, 1, [52, 0, 0, 0, 0], [53, 54, 99])
    assert suffix.ingested[1] == 1
    # Ingested: two prompt tokens of context, the response, a separator.
    assert suffix.cursor.tolist() == [2 + 6 + 1, 1]
    assert suffix.corpus[:9].tolist() == [41, 42, 50, 51, 52, 53, 54, 99, -1]
    # A later round of the stopped slot adds nothing.
    _decode(suffix, 1, [99, 0, 0, 0, 0], [0])
    assert int(suffix.cursor[0]) == 9
    # Another request ending in "42 50" drafts the stored response.
    window = _prefill(suffix, 3, [7, 42], 50)
    assert window[0].tolist() == [50, 51, 52, 53, 54]
    assert suffix.rows["match"][0] == 2
    assert suffix.rows["sources"][0] == 1
    assert suffix.rows["drafts"][0] == 4


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_corpus_drafts_follow_the_majority_continuation(device):
    suffix = Suffix(device, corpus_tokens=1024)
    for slot, (first, reply) in enumerate(
        [(1, [10, 11, 12]), (2, [10, 11, 12]), (3, [20, 21, 22])]
    ):
        _prefill(suffix, slot, [first, 8], 9)
        suffix.stopped[slot] = True
        _decode(suffix, slot, [9, 0, 0, 0, 0], reply)
    assert suffix.cursor.tolist() == [18 + 3, 3]
    # Three earlier "8 9": two continue with 10 11 12, the newest with 20.
    # The chain ends at the documents' separators: the last slot is filler
    # (the newest token), not the next document's first token.
    window = _prefill(suffix, 4, [4, 8], 9)
    assert window[0].tolist() == [9, 10, 11, 12, 9]
    assert suffix.rows["match"][0] == 2
    assert suffix.rows["drafts"][0] == 3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_corpus_chains_score_by_path_probability(device):
    suffix = Suffix(device, corpus_tokens=1024)
    # Three responses after "6 8 9", then two after "7 8 9" that split at
    # their third token (the last one is the newest).
    stored = [
        ([6, 8], [20, 21, 22, 23]),
        ([6, 8], [20, 21, 22, 23]),
        ([6, 8], [20, 21, 22, 23]),
        ([7, 8], [30, 31, 32, 33]),
        ([7, 8], [30, 31, 34, 35]),
    ]
    for slot, (prompt, reply) in enumerate(stored):
        _prefill(suffix, slot, prompt, 9)
        suffix.stopped[slot] = True
        _decode(suffix, slot, [9, 0, 0, 0, 0], reply)
    window = _prefill(suffix, 5, [5, 7, 8], 9)
    # Matching "7 8 9" (2 occurrences) scores (2 + 2 + 1 + 1) / 2 = 3; matching
    # "8 9" (5 occurrences, 3 agreeing) scores 4 * 3 / 5 = 2.4. Summed per-step
    # vote shares would rank them the other way (3.5 against 3.6).
    assert window[0].tolist() == [9, 30, 31, 34, 35]
    assert suffix.rows["match"][0] == 3
    assert suffix.rows["drafts"][0] == 4


def test_padding_rows_write_nothing():
    suffix = Suffix("cpu", corpus_tokens=1024)
    per_slot = [suffix.history, suffix.response_start, suffix.ingested]
    shared = [suffix.corpus, suffix.index, suffix.cursor]
    before = [t.clone() for t in per_slot + shared]
    suffix.round([PADDING], [[1, 2, 3]], [4], [0], num_extends=1, num_prefill_outputs=1)
    # Only the padding slot's own rows may change.
    for old, new in zip(before[:3], per_slot):
        assert torch.equal(old[:PADDING], new[:PADDING])
    for old, new in zip(before[3:], shared):
        assert torch.equal(old, new)
    assert suffix.rows["window"][0].tolist() == [0] * WIDTH


def _random_rounds(device: str, seed: int) -> list[torch.Tensor]:
    """Rounds over repetitive random text: prefills, decodes, stops, padding."""
    generator = torch.Generator().manual_seed(seed)
    suffix = Suffix(device, corpus_tokens=1024)
    text = torch.randint(0, 6, (4096,), generator=generator).tolist()
    windows = []
    cursor = 0

    def take(n):
        nonlocal cursor
        cursor += n
        return text[cursor - n : cursor]

    for _ in range(6):
        slots = [0, 1, 2, 3]
        prompts = [
            take(int(n)) for n in torch.randint(3, 40, (4,), generator=generator)
        ]
        for slot in slots:
            suffix.valid[slot] = 0
            suffix.stopped[slot] = False
        windows.append(
            suffix.round(
                slots + [PADDING],
                prompts + [[1]],
                take(3) + [0],
                [0] * 5,
                num_extends=5,
                num_prefill_outputs=3,
            )
        )
        for step in range(8):
            accepts = torch.randint(1, WIDTH + 1, (4,), generator=generator).tolist()
            if step == 7:
                suffix.stopped[0:3] = True
            inputs = [[int(windows[-1][row, 0])] + take(WIDTH - 1) for row in range(4)]
            outputs = [t for _ in range(4) for t in take(WIDTH)] + [0] * WIDTH
            windows.append(
                suffix.round(
                    slots + [PADDING],
                    inputs + [[0] * WIDTH],
                    outputs,
                    accepts + [1],
                    num_extends=0,
                    num_prefill_outputs=0,
                )
            )
    return windows + suffix.state()


@requires_cuda
@pytest.mark.parametrize("seed", [0, 1])
def test_kernels_match_the_reference(seed):
    expected = _random_rounds("cpu", seed)
    actual = _random_rounds("cuda", seed)
    for want, got in zip(expected, actual):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


@requires_cuda
def test_runs_are_deterministic():
    first = _random_rounds("cuda", 3)
    second = _random_rounds("cuda", 3)
    for a, b in zip(first, second):
        assert torch.equal(a, b)


@requires_cuda
def test_batch_shapes_do_not_recompile():
    suffix = Suffix("cuda", corpus_tokens=1024, max_bs=64)
    _prefill(suffix, 1, [1, 2, 3, 1, 2], 3)
    _decode(suffix, 1, [3, 1, 2, 3, 1], [1])
    kernels = (
        _suffix_append_history_kernel,
        _suffix_match_history_kernel,
        _suffix_propose_kernel,
        _suffix_ingest_kernel,
    )
    with assert_no_triton_compile(*kernels):
        for bs in (1, 3, 16, 17, 33):
            slots = [PADDING] * bs
            slots[0] = 1
            suffix.round(
                slots,
                [[3] * WIDTH] * bs,
                [3] * (WIDTH * bs),
                [2] * bs,
                num_extends=0,
                num_prefill_outputs=0,
            )
            slots[0] = 2
            suffix.valid[2] = 0
            suffix.round(
                slots,
                [list(range(bs + 2))] + [[1]] * (bs - 1),
                [7] * bs,
                [0] * bs,
                num_extends=bs,
                num_prefill_outputs=1,
            )


@requires_cuda
def test_history_rows_past_two_billion_elements():
    # Slot 2 of a [3, 2**30] history starts at element 2**31.
    rows, capacity = 3, 1 << 30
    free, _ = torch.cuda.mem_get_info()
    if free < rows * capacity * 4 + (1 << 30):
        pytest.skip("needs 13 GiB of free device memory")
    history = torch.zeros((rows, capacity), dtype=torch.int32, device="cuda")
    device = "cuda"
    slot = torch.tensor([2], dtype=torch.int64, device=device)
    valid = torch.tensor([0, 0, capacity - 3], dtype=torch.int32, device=device)
    lengths = torch.zeros(1, dtype=torch.int32, device=device)
    keys = torch.zeros(1, dtype=torch.int64, device=device)
    response_start = torch.zeros(rows, dtype=torch.int32, device=device)
    ingested = torch.zeros(rows, dtype=torch.int8, device=device)
    history[2, capacity - 8 :] = torch.tensor([4, 5, 6, 4, 5, 0, 0, 0], device=device)
    suffix_append_history(
        slot,
        valid,
        torch.tensor([6, 0, 0, 0, 0], dtype=torch.int32, device=device),
        torch.tensor([0, 5], dtype=torch.int32, device=device),
        torch.tensor([5], dtype=torch.int32, device=device),
        torch.tensor([4, 5, 0, 0, 0], dtype=torch.int32, device=device),
        torch.tensor([2], dtype=torch.int32, device=device),
        history,
        lengths,
        keys,
        response_start,
        ingested,
        num_extends=0,
        num_prefill_outputs=0,
        decode_width=5,
        padding_index=rows,
    )
    assert history[2, capacity - 8 :].tolist() == [4, 5, 6, 4, 5, 6, 4, 5]
    assert int(lengths[0]) == capacity
    suffix_match_history(slot, history, lengths, keys, max_depth=4, padding_index=rows)
    window = torch.zeros((1, 4), dtype=torch.int32, device=device)
    empty = torch.zeros(0, dtype=torch.int32, device=device)
    scratch = torch.zeros(1, dtype=torch.int32, device=device)
    suffix_propose(
        slot,
        history,
        lengths,
        keys,
        empty,
        torch.empty((2, 0, 1), dtype=torch.int64, device=device),
        torch.zeros(2, dtype=torch.int64, device=device),
        torch.zeros(rows, dtype=torch.bool, device=device),
        response_start,
        ingested,
        window,
        scratch.clone(),
        torch.zeros(1, dtype=torch.int8, device=device),
        scratch.clone(),
        scratch.clone(),
        scratch.clone(),
        max_depth=4,
        ingest_context=0,
        padding_index=rows,
    )
    assert window[0].tolist() == [5, 6, 4, 5]
