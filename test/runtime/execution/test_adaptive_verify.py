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

"""Adaptive verification: learned confidences, packed plans, the budget."""

import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

# CPU-only; scheduled in runtime-1gpu because it imports the full runtime.
register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.adaptive_verify import (  # noqa: E402
    AdaptiveVerifier,
)
from tokenspeed.runtime.execution.input_buffer import InputBuffers  # noqa: E402

WIDTH = 4
POOL = 8
PADDING = POOL - 1


def _verifier(max_bs: int = 8) -> AdaptiveVerifier:
    return AdaptiveVerifier(
        width=WIDTH, num_sources=3, pool_rows=POOL, max_bs=max_bs, device="cpu"
    )


def test_counters_learn_tried_and_accepted_positions():
    v = _verifier()
    slots = torch.tensor([1, 2, PADDING], dtype=torch.int64)
    v.slot_source[1], v.slot_bucket[1] = 0, 2
    v.slot_source[2], v.slot_bucket[2] = 1, 0
    v.slot_drafts[1] = v.slot_drafts[2] = WIDTH - 1
    # Row 0 computed the whole window and accepted 2 tokens (1 draft); row 1
    # computed 2 rows and accepted both (its 1 draft, then the bonus).
    v.verified[:3] = torch.tensor([WIDTH, 2, WIDTH])
    v.learn(
        slots,
        torch.tensor([2, 2, 1], dtype=torch.int32),
        num_extends=0,
        padding_index=PADDING,
    )
    assert v.trials[0, 2].tolist() == [1, 1, 0]
    assert v.accepts[0, 2].tolist() == [1, 0, 0]
    assert v.trials[1, 0].tolist() == [1, 0, 0]
    assert v.accepts[1, 0].tolist() == [1, 0, 0]
    assert int(v.trials.sum()) == 3


def test_filler_positions_are_not_learned():
    v = _verifier()
    slots = torch.tensor([1], dtype=torch.int64)
    # One real draft, then filler: accepting everything counts position 0 only.
    v.slot_drafts[1] = 1
    v.learn(
        slots,
        torch.tensor([WIDTH], dtype=torch.int32),
        num_extends=0,
        padding_index=PADDING,
    )
    assert v.trials[0, 0].tolist() == [1, 0, 0]
    assert v.accepts[0, 0].tolist() == [1, 0, 0]


def test_confidence_is_the_running_product_of_smoothed_rates():
    v = _verifier()
    v.trials[0, 1] = torch.tensor([8, 6, 2])
    v.accepts[0, 1] = torch.tensor([6, 2, 0])
    slots = torch.tensor([3, PADDING], dtype=torch.int64)
    v.assign(
        slots,
        torch.tensor([0, 2], dtype=torch.int8),
        torch.tensor([1, 0], dtype=torch.int32),
        torch.tensor([WIDTH - 1, 0], dtype=torch.int32),
        padding_index=PADDING,
    )
    rates = torch.tensor([7 / 10, 3 / 8, 1 / 4])
    torch.testing.assert_close(v.slot_values[3], torch.cumprod(rates, 0))
    assert v.slot_drafts[3] == WIDTH - 1
    assert v.slot_values[PADDING].tolist() == [-1.0] * (WIDTH - 1)
    assert v.row_values[1].tolist() == [0.0] * (WIDTH - 1)


def test_filler_slots_have_no_confidence():
    v = _verifier()
    slots = torch.tensor([3], dtype=torch.int64)
    v.assign(
        slots,
        torch.tensor([1], dtype=torch.int8),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        padding_index=PADDING,
    )
    values = v.slot_values[3].tolist()
    assert values[0] == 0.5 and values[1:] == [0.0] * (WIDTH - 2)


def test_a_packed_forward_verifies_the_most_confident_prefixes():
    v = _verifier()
    ib = InputBuffers(
        max_bs=8,
        max_num_tokens=64,
        state_write_padding_pool_index=PADDING,
        device="cpu",
    )
    slots = torch.tensor([1, 2], dtype=torch.int64)
    v.slot_values[1] = torch.tensor([0.9, 0.8, 0.1])
    v.slot_values[2] = torch.tensor([0.5, 0.05, 0.01])
    native = torch.arange(100, 108, dtype=torch.int32)
    ib.input_ids_buf[:8] = native
    ib.positions_buf[:8] = torch.arange(8)
    ctx = SimpleNamespace(
        bs=2,
        num_extends=0,
        input_num_tokens=8,
        global_num_tokens=None,
        gather_ids=None,
        packed_decode=None,
    )
    v.set_query_extent(5)  # 2 anchors + the 3 best slots: 0.9, 0.8, 0.5
    with v.target_forward(ctx, ib, slots=slots, padding_index=PADDING):
        assert ctx.input_num_tokens == 5
        assert ctx.packed_decode.rows.tolist() == [0, 1, 2, 4, 5]
        assert ib.input_ids_buf[:5].tolist() == [100, 101, 102, 104, 105]
        logits = torch.arange(5, dtype=torch.float32)[:, None]
    assert ctx.input_num_tokens == 8 and ctx.packed_decode is None
    assert torch.equal(ib.input_ids_buf[:8], native)
    assert v.verified[:2].tolist() == [3, 2]
    ids = torch.arange(5, dtype=torch.int32)
    hidden = torch.arange(5, dtype=torch.float32)[:, None]
    out = v.unpack(
        SimpleNamespace(
            next_token_logits=logits, next_token_ids=ids, hidden_states=hidden
        )
    )
    # Verify reads the logits and ids on the packed rows, by the CSR.
    assert out.next_token_logits is logits and out.next_token_ids is ids
    assert v.packed_query_start_loc().tolist() == [0, 3, 5]
    # Hidden states return to the native rows; a dropped row reads its
    # request's last computed row.
    assert out.hidden_states.flatten().tolist() == [0, 1, 2, 2, 3, 4, 4, 4]
    v.finish_verify()
    assert v.packed_query_start_loc() is None


def test_native_forwards_keep_the_whole_window():
    v = _verifier()
    ib = InputBuffers(
        max_bs=8,
        max_num_tokens=64,
        state_write_padding_pool_index=PADDING,
        device="cpu",
    )
    ctx = SimpleNamespace(
        bs=2,
        num_extends=0,
        input_num_tokens=8,
        global_num_tokens=None,
        gather_ids=None,
        packed_decode=None,
    )
    v.set_query_extent(8)
    with v.target_forward(ctx, ib, slots=torch.tensor([1, 2]), padding_index=PADDING):
        assert ctx.packed_decode is None
    assert v.verified[:2].tolist() == [WIDTH, WIDTH]
    assert v.packed_query_start_loc() is None


def test_budget_tries_each_graph_once_then_maximizes_tokens_per_ms():
    v = _verifier(max_bs=16)
    bs = 8
    capacities = v.capacities(bs)
    assert capacities == (16, 24, bs * WIDTH)
    # A graph not yet measured is tried first.
    v.costs[(bs, 16)] = (12.0, 1)
    assert v.choose(live_bs=bs, graph_bs=bs) == 24
    for q in capacities:
        v.costs[(bs, q)] = (10.0 + q / 8, 1)
    # A lagged round where every request's first draft is sure, the rest hopeless.
    summary = v._summaries[0]
    summary.values[:bs] = torch.tensor([1.0, 0.0, 0.0])
    summary.live, summary.ready = bs, None
    gains = v.expected_tokens(capacities, live_bs=bs, graph_bs=bs)
    assert gains == {16: 16.0, 24: 16.0, 32: 16.0}
    assert v.choose(live_bs=bs, graph_bs=bs) == 16
    # Every draft sure: the full window returns the most tokens per ms.
    summary.values[:bs] = 1.0
    assert v.choose(live_bs=bs, graph_bs=bs) == bs * WIDTH
    assert v.capacities(2) == (2 * WIDTH,)


def test_packed_rows_expand_slices_of_one_projection_in_one_gather():
    from tokenspeed.runtime.execution.packed_decode import PackedDecodeRows

    rows = torch.tensor([0, 1, 4])
    fill = torch.tensor([0, 1, 1, 1, 2, 2, 2, 2])
    packed = PackedDecodeRows(rows=rows, fill=fill, native_tokens=8)
    qkv = torch.arange(15.0).view(3, 5)
    q, k, v = qkv.split([3, 1, 1], dim=1)
    native = packed.expand(q, k, v)
    assert [t.shape for t in native] == [(8, 3), (8, 1), (8, 1)]
    assert torch.equal(native[0], q[fill]) and torch.equal(native[2], v[fill])
    # Unrelated tensors expand one by one.
    other = packed.expand(q.contiguous(), torch.ones(3, 2))
    assert torch.equal(other[0], q[fill])
    positions = torch.tensor([[5, 6, 9]] * 3)
    assert packed.expand_positions(positions) is packed.expand_positions(positions)
    assert packed.expand_positions(positions)[0].tolist() == [5, 6, 6, 6, 9, 9, 9, 9]
    assert torch.equal(packed.gather(native[0]), q)


def test_a_mixed_round_packs_only_its_decode_rows():
    """A MIXED round keeps its prompt rows and packs each decode request's
    window to the policy's rows per request; its logits gather each prompt's
    last row and every packed verify row."""
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    v = _verifier()
    ib = InputBuffers(
        max_bs=8,
        max_num_tokens=64,
        state_write_padding_pool_index=PADDING,
        device="cpu",
    )
    decodes = 4
    prompt_rows = 5
    native = prompt_rows + decodes * WIDTH
    slots = torch.tensor([6, 1, 2, 3, 4], dtype=torch.int64)
    for slot in range(1, 5):
        v.slot_values[slot] = torch.tensor([0.5, 0.1, 0.01])
    v.slot_values[2] = torch.tensor([0.9, 0.8, 0.7])
    v.slot_values[3] = v.slot_values[4] = torch.tensor([0.3, 0.1, 0.01])
    ib.input_ids_buf[:native] = torch.arange(100, 100 + native, dtype=torch.int32)
    # The policy chose 2 rows per request at a batch of 4 decodes.
    v._policy_rows[4] = 2

    class _PackingBackend:
        """The attention boundary: it is told which window rows a MIXED round keeps."""

        def __init__(self):
            self.packed = None

        def supports_packed_mixed_verify(self):
            return True

        def pack_mixed_verify(self, decode_rows, counts):
            self.packed = (decode_rows.tolist(), counts.tolist())

    backend = _PackingBackend()
    ctx = SimpleNamespace(
        bs=1 + decodes,
        num_extends=1,
        forward_mode=ForwardMode.MIXED,
        attn_backend=backend,
        input_num_tokens=native,
        global_num_tokens=None,
        gather_ids=torch.tensor([4, *range(prompt_rows, native)]),
        packed_decode=None,
    )
    with v.target_forward(ctx, ib, slots=slots, padding_index=PADDING):
        assert ctx.input_num_tokens == prompt_rows + 2 * decodes
        rows = v._packed.rows.tolist()
        # Prompt rows, then the 4 anchors and the 4 best drafts (request 1's
        # three, request 0's first).
        assert rows[:prompt_rows] == list(range(prompt_rows))
        assert sorted(rows[prompt_rows:]) == [5, 6, 9, 10, 11, 12, 13, 17]
        assert ctx.gather_ids.tolist() == [4, *range(prompt_rows, 13)]
        assert ib.input_ids_buf[:5].tolist() == [100, 101, 102, 103, 104]
        # No mixer expands: the backend attends the kept rows themselves.
        assert ctx.packed_decode is None
        kept, counts = backend.packed
        assert sorted(kept) == [0, 1, 4, 5, 6, 7, 8, 12]
        assert counts == [2, 4, 1, 1]
    assert v.verified[:5].tolist() == [WIDTH, 2, 4, 1, 1]
    assert v.packed_query_start_loc().tolist() == [0, 2, 6, 7, 8]
    assert ctx.input_num_tokens == native
    assert ctx.gather_ids.tolist() == [4, *range(prompt_rows, native)]


def test_a_packed_forward_reads_the_packed_rows_of_an_mrope_override():
    from unittest.mock import Mock

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.model_runner import ModelRunner

    ib = InputBuffers(
        max_bs=8,
        max_num_tokens=64,
        state_write_padding_pool_index=PADDING,
        device="cpu",
    )
    seen = {}

    class Model:
        def forward(self, ctx, input_ids, positions, **kwargs):
            seen["positions"] = positions
            return positions

    runner = ModelRunner.__new__(ModelRunner)
    runner.model = Model()
    runner.is_generation = True
    runner.model_config = SimpleNamespace(requires_request_token_history=False)
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.model_runner = runner
    executor.input_buffers = ib
    executor.config = SimpleNamespace(
        model_is_mrope=True, pp_size=1, data_parallel_size=1
    )
    executor.attn_backend = SimpleNamespace(prepare_prefill_metadata=Mock())
    executor._active_multimodal_context = None
    executor.prefill_graph = SimpleNamespace(can_run=lambda ctx, mm: False)
    # A multimodal forward's override spans the 8 native rows; packing kept 5
    # and rewrote the buffer's leading rows.
    ib.mrope_positions_buf[:, :8] = torch.arange(8)
    executor._active_positions_override = ib.mrope_positions_buf[:, :8]
    ib.mrope_positions_buf[:, :5] = torch.tensor([0, 1, 2, 4, 5])
    ctx = SimpleNamespace(
        input_num_tokens=5, forward_mode=ForwardMode.MIXED, bs=2, query_shard=None
    )
    executor._run_target_forward(ctx)
    assert seen["positions"].tolist() == [[0, 1, 2, 4, 5]] * 3
