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

"""Suffix decoding drafts from the request's history and finished responses."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

# CPU-only; scheduled in runtime-1gpu because it imports the full runtime.
register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter import (  # noqa: E402
    drafter_reads_request_token_history,
    get_drafter_impl,
)
from tokenspeed.runtime.execution.drafter.suffix import (  # noqa: E402
    SuffixDecodingConfig,
    SuffixDrafter,
)
from tokenspeed.runtime.execution.input_buffer import InputBuffers  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402

WIDTH = 4
MAX_BS = 4
POOL_SIZE = 6  # request slots; row POOL_SIZE is graph padding
PADDING = POOL_SIZE


def _executor_side(corpus_tokens: int):
    """The drafter over real runtime states and the input buffers it reads."""
    states = RuntimeStates(
        req_pool_size=POOL_SIZE,
        input_vocab_size=100,
        vocab_size=100,
        output_length=WIDTH,
        device="cpu",
    )
    states.init_request_token_history(64)
    buffers = InputBuffers(
        max_bs=MAX_BS,
        max_num_tokens=64,
        state_write_padding_pool_index=PADDING,
        device="cpu",
    )
    drafter = SuffixDrafter(
        spec_num_tokens=WIDTH,
        runtime_states=states,
        input_buffers=buffers,
        vocab_size=100,
        config=SuffixDecodingConfig(
            max_depth=8, corpus_tokens=corpus_tokens, adaptive_verification=False
        ),
    )
    return drafter, states, buffers


def _forward(drafter, states, buffers, rows, *, num_extends, num_prefill_outputs):
    """Lay out one forward as the executor does, run the drafter after verify
    and advance the committed frontier. ``rows`` are (slot, inputs, outputs,
    accepted) per request."""
    bs = len(rows)
    offset = 0
    for i, (slot, inputs, _, _) in enumerate(rows):
        buffers.state_write_req_pool_indices_buf[i] = slot
        buffers.input_start_offsets_buf[i] = offset
        buffers.input_lengths_buf[i] = len(inputs)
        buffers.input_ids_buf[offset : offset + len(inputs)] = torch.tensor(inputs)
        offset += len(inputs)
    buffers.input_start_offsets_buf[bs] = offset
    outputs = torch.tensor([t for _, _, out, _ in rows for t in out], dtype=torch.int32)
    accepts = torch.tensor([a for *_, a in rows], dtype=torch.int32)
    layout = ForwardOutputLayout(
        num_extends, num_prefill_outputs, bs - num_extends, WIDTH
    )
    window = drafter.run(
        SimpleNamespace(bs=bs, output_layout=layout), None, outputs, accepts
    ).clone()
    for i, (slot, inputs, _, accepted) in enumerate(rows):
        states.valid_cache_lengths[slot] += len(inputs) if i < num_extends else accepted
    return window


def _admit(states, slot):
    states.reset_states(torch.tensor([slot]), torch.tensor([0], dtype=torch.int32))


def test_suffix_is_a_model_free_history_reader():
    assert get_drafter_impl("SUFFIX", None) is SuffixDrafter
    assert drafter_reads_request_token_history("SUFFIX")
    assert not drafter_reads_request_token_history("MTP")
    drafter, states, buffers = _executor_side(corpus_tokens=0)
    assert (
        drafter.idle_forward_global_num_tokens([8], [2], global_num_decodes=[2]) == []
    )
    with pytest.raises(ValueError, match="must not load a draft model"):
        SuffixDrafter(
            spec_num_tokens=WIDTH,
            draft_model_runner=object(),
            runtime_states=states,
            input_buffers=buffers,
            config=SuffixDecodingConfig(
                max_depth=8, corpus_tokens=0, adaptive_verification=False
            ),
        )


def test_drafts_follow_the_request_and_survive_mixed_rounds():
    drafter, states, buffers = _executor_side(corpus_tokens=0)
    _admit(states, 1)
    _admit(states, 2)
    # Slot 1 completes its prompt, slot 2 is mid-chunk (no sampled token).
    window = _forward(
        drafter,
        states,
        buffers,
        [(1, [3, 4, 5, 9, 3, 4], [5], 0), (2, [7, 7], [], 0)],
        num_extends=2,
        num_prefill_outputs=1,
    )
    # Slot 1's history 3 4 5 9 3 4 5 continues as 9 3 4 after "3 4 5".
    assert window[0].tolist() == [5, 9, 3, 4]
    # Slot 1 decodes: two drafts accepted, the bonus 8 is new.
    window = _forward(
        drafter,
        states,
        buffers,
        [(2, [7, 7], [6], 0), (1, [5, 9, 3, 4], [9, 3, 8, 0], 3)],
        num_extends=1,
        num_prefill_outputs=1,
    )
    history = states.request_token_history_ids
    assert history[1, :10].tolist() == [3, 4, 5, 9, 3, 4, 5, 9, 3, 8]
    assert window[1, 0] == 8
    assert history[2, :5].tolist() == [7, 7, 7, 7, 6]


def test_a_stopped_request_drafts_for_the_next_one():
    drafter, states, buffers = _executor_side(corpus_tokens=1024)
    _admit(states, 0)
    _forward(
        drafter,
        states,
        buffers,
        [(0, [1, 2], [30], 0)],
        num_extends=1,
        num_prefill_outputs=1,
    )
    states.stopped[0] = True  # the sampling epilogue ends it this round
    _forward(
        drafter,
        states,
        buffers,
        [(0, [30, 0, 0, 0], [31, 32, 33, 34], 4)],
        num_extends=0,
        num_prefill_outputs=0,
    )
    # Prompt 1 2 (fewer than INGEST_CONTEXT tokens), response 30..34, then
    # the document separator.
    assert drafter.corpus_counts.tolist() == [7 + 1, 1]
    assert int(drafter.corpus_tokens[7]) == -1
    _admit(states, 3)
    window = _forward(
        drafter,
        states,
        buffers,
        [(3, [9, 2], [30], 0)],
        num_extends=1,
        num_prefill_outputs=1,
    )
    assert window[0].tolist() == [30, 31, 32, 33]


def test_slot_state_round_trip_moves_the_ingest_bookkeeping():
    drafter, _, _ = _executor_side(corpus_tokens=1024)
    drafter.response_start[2] = 17
    drafter.ingested[2] = 0
    image = torch.zeros(drafter.slot_state_bytes(), dtype=torch.uint8)
    drafter.export_slot_state(2, image, None, admission_id=1)
    drafter.import_slot_state(4, image, None, admission_id=1)
    assert drafter.response_start[4] == 17
    assert drafter.ingested[4] == 0
