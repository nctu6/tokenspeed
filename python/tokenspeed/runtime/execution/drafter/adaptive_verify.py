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

"""Adaptive verification: verify only the draft slots worth their cost.

A drafter proposes a fixed-width window; under load, verifying its unlikely
tail costs more target compute than it returns. Each round:

1. Confidence (device). Every draft slot gets the probability that the
   target accepts it and all slots before it: the product of per-position
   acceptance rates learned online from what the target actually accepted,
   kept per draft source, match-length bucket and position as integer
   counters (Laplace-smoothed, halved every ``HALVING_ROUNDS`` rounds).
2. Budget (host). Before a decode graph replays, the host picks how many
   rows the forward computes: one of the captured token capacities, the
   one with the most expected accepted tokens per measured millisecond. The
   expected tokens come from the confidences of a round ``SUMMARY_LAG``
   rounds back (a non-blocking copy, never a wait on the current round);
   the costs are each graph's measured replay times (a graph not yet
   replayed is tried once first, and one not chosen for
   ``REMEASURE_DECISIONS`` decisions once more, so one noisy sample does not
   rule it out for good).
3. Plan (device, inside the graph). The capacity's extra rows go to the
   most confident slots of the batch; a request keeps a prefix of its
   window. The target's token-wise layers run on the packed rows
   (``execution/packed_decode.py``), the logits return to the native
   layout, and verify cuts each request's accepted length at the rows it
   computed.

Only decode graphs pack; eager forwards and small batches verify the whole
window. One rank's measured costs choose its capacities, so the policy runs
on single-GPU engines (``ServerArgs`` refuses it under parallelism).
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from tokenspeed.runtime.execution.packed_decode import PackedDecodeRows
from tokenspeed.runtime.utils import get_colorful_logger

logger = get_colorful_logger(__name__)
# Budget decisions between two policy reports in the log.
REPORT_INTERVAL = 2000

# Rows per request a packed graph computes on average; the native width is
# always captured too.
PACKED_ROWS_PER_REQUEST = (2, 3, 5)
# Smallest batch whose decode graphs get packed capacities.
MIN_PACKED_BATCH = 4
# Match-length buckets of the confidence counters: 0, 1, 2, 3-4, 5-8, 9-16, 17+.
LENGTH_BUCKET_BOUNDS = (1, 2, 3, 5, 9, 17)
# Counters halve every this many decode rounds, so the rates track drift.
HALVING_ROUNDS = 1024
# The confidence summary a budget decision reads is this many rounds old.
SUMMARY_LAG = 2
# Weight of a new replay time in a graph's running mean.
COST_EMA = 0.1
# Decisions after which a graph the policy has not chosen is measured again.
REMEASURE_DECISIONS = 500


@dataclass
class _Summary:
    """One round's confidences, copied to the host without a wait."""

    values: torch.Tensor  # pinned [max_bs, width - 1] float32
    live: int
    ready: torch.cuda.Event | None


class AdaptiveVerifier:
    """Confidences, budgets and packed plans for one drafter.

    Args:
        width: The drafter's verify window, anchor included.
        num_sources: Draft sources the drafter reports (its ``sources`` codes).
        pool_rows: Request slots, the graph padding slot included.
        max_bs: Largest batch.
        device: Where the state lives.
    """

    def __init__(
        self,
        *,
        width: int,
        num_sources: int,
        pool_rows: int,
        max_bs: int,
        device: torch.device,
    ) -> None:
        if width < 2:
            raise ValueError("adaptive verification needs at least one draft slot")
        self.width = width
        drafts = width - 1
        buckets = len(LENGTH_BUCKET_BOUNDS) + 1
        # Acceptance counters: [source, length bucket, draft position].
        self.trials = torch.zeros(
            (num_sources, buckets, drafts), dtype=torch.int64, device=device
        )
        self.accepts = torch.zeros_like(self.trials)
        self.rounds = torch.zeros((), dtype=torch.int64, device=device)
        self.bucket_bounds = torch.tensor(
            LENGTH_BUCKET_BOUNDS, dtype=torch.int32, device=device
        )
        # Per slot: what its pending window was drafted from, and each draft
        # slot's confidence.
        self.slot_source = torch.zeros(pool_rows, dtype=torch.int64, device=device)
        self.slot_bucket = torch.zeros(pool_rows, dtype=torch.int64, device=device)
        self.slot_values = torch.zeros(
            (pool_rows, drafts), dtype=torch.float32, device=device
        )
        # Per batch row: the rows this forward computes for the request
        # (anchor included), and the round's confidences for the summary.
        self.verified = torch.full((max_bs,), width, dtype=torch.int64, device=device)
        self.row_values = torch.zeros(
            (max_bs, drafts), dtype=torch.float32, device=device
        )
        # Host side.
        self._query_tokens: int | None = None
        self._packed: PackedDecodeRows | None = None
        # Native row -> packed row its logits come from (a dropped row reads
        # its request's last computed row), set by a packed forward.
        self._fill: torch.Tensor | None = None
        self._saved: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._summaries: deque[_Summary] = deque(
            _Summary(
                values=torch.zeros(
                    (max_bs, drafts),
                    dtype=torch.float32,
                    pin_memory=torch.device(device).type == "cuda",
                ),
                live=0,
                ready=None,
            )
            for _ in range(SUMMARY_LAG + 1)
        )
        # (graph batch, query tokens) -> (mean replay ms, samples).
        self.costs: dict[tuple[int, int], tuple[float, int]] = {}
        # The native-layout logits a packed forward's rows are written into;
        # rows it drops keep older finite values that verify never reads.
        self._native_logits: torch.Tensor | None = None
        self._timings: deque = deque()
        self._chosen: tuple[int, int] | None = None
        # (graph batch, query tokens) -> the decision count it was last chosen at.
        self._last_chosen: dict[tuple[int, int], int] = {}
        # Rows per request each decision chose since the last report.
        self._report: dict[float, int] = {}
        self._decisions = 0

    # ------------------------------------------------------------------
    # Capacities and the host policy
    # ------------------------------------------------------------------

    def capacities(self, bs: int) -> tuple[int, ...]:
        """Query-token capacities captured for a decode batch of ``bs``, ascending."""
        full = bs * self.width
        if bs < MIN_PACKED_BATCH:
            return (full,)
        packed = {bs * rows for rows in PACKED_ROWS_PER_REQUEST if rows < self.width}
        return (*sorted(packed), full)

    def choose(self, *, live_bs: int, graph_bs: int) -> int:
        """The query tokens of the next decode graph replay (host, no wait)."""
        capacities = self.capacities(graph_bs)
        if len(capacities) == 1:
            self._chosen = (graph_bs, capacities[0])
            return capacities[0]
        self._drain_timings()
        unmeasured = [q for q in capacities if (graph_bs, q) not in self.costs]
        stale = [
            q
            for q in capacities
            if self._decisions - self._last_chosen.get((graph_bs, q), 0)
            > REMEASURE_DECISIONS
        ]
        if unmeasured:
            # A pending replay of it is not counted yet: keep trying it.
            q = unmeasured[0]
        elif stale:
            q = stale[0]
        else:
            gains = self.expected_tokens(capacities, live_bs=live_bs, graph_bs=graph_bs)
            q = max(capacities, key=lambda q: gains[q] / self.costs[(graph_bs, q)][0])
        self._chosen = (graph_bs, q)
        self._last_chosen[(graph_bs, q)] = self._decisions
        self._log_decision(graph_bs, q, live_bs, capacities)
        return q

    def _log_decision(
        self, graph_bs: int, q: int, live_bs: int, capacities: tuple[int, ...]
    ) -> None:
        rows = round(q / graph_bs, 1)
        self._report[rows] = self._report.get(rows, 0) + 1
        self._decisions += 1
        if self._decisions % REPORT_INTERVAL:
            return
        gains = self.expected_tokens(capacities, live_bs=live_bs, graph_bs=graph_bs)
        costs = {
            q: round(self.costs[(graph_bs, q)][0], 2)
            for q in capacities
            if (graph_bs, q) in self.costs
        }
        logger.info(
            f"Adaptive verification: rows per request chosen {dict(sorted(self._report.items()))}; "
            f"at batch {graph_bs}: expected tokens "
            f"{ {q: round(g, 1) for q, g in gains.items()} }, measured ms {costs}"
        )
        self._report = {}

    def expected_tokens(
        self, capacities: tuple[int, ...], *, live_bs: int, graph_bs: int
    ) -> dict[int, float]:
        """Expected emitted tokens per capacity, from a lagged round's confidences.

        Each live request emits its anchor's token; every extra row adds the
        confidence of the slot it verifies. The lagged round's best slots are
        rescaled to this round's batch size.
        """
        summary = self._summaries[0]
        if summary.ready is not None:
            summary.ready.synchronize()
        if summary.live == 0:
            # No history yet: count every slot as a sure acceptance.
            return {q: float(min(q, live_bs * self.width)) for q in capacities}
        values = summary.values[: summary.live].numpy().ravel()
        best = np.sort(values)[::-1]
        prefix = np.concatenate([[0.0], np.cumsum(best)])
        scale = live_bs / summary.live
        gains = {}
        for q in capacities:
            extra = max(q - graph_bs, 0) / scale
            whole = min(int(extra), best.size)
            gains[q] = live_bs + scale * float(prefix[whole])
        return gains

    def record_summary(self, live_bs: int) -> None:
        """Copy this round's confidences to the host behind the forward."""
        oldest = self._summaries.popleft()
        oldest.values.copy_(self.row_values, non_blocking=True)
        oldest.live = live_bs
        event = torch.cuda.Event()
        event.record()
        oldest.ready = event
        self._summaries.append(oldest)

    def replay(self, graph: torch.cuda.CUDAGraph) -> None:
        """Replay a decode graph, timing it under the capacity it was chosen for."""
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        if self._chosen is not None:
            self._timings.append((self._chosen, start, end))
            self._chosen = None

    def _drain_timings(self) -> None:
        while self._timings and self._timings[0][2].query():
            key, start, end = self._timings.popleft()
            ms = start.elapsed_time(end)
            mean, samples = self.costs.get(key, (ms, 0))
            mean = ms if samples == 0 else (1 - COST_EMA) * mean + COST_EMA * ms
            self.costs[key] = (max(mean, 1e-3), samples + 1)

    # ------------------------------------------------------------------
    # Device state (all tensor ops, captured with the decode graph)
    # ------------------------------------------------------------------

    def length_buckets(self, match_lengths: torch.Tensor) -> torch.Tensor:
        return torch.bucketize(
            match_lengths.to(torch.int32), self.bucket_bounds, right=True
        )

    def learn(
        self,
        slots: torch.Tensor,
        accept_lengths: torch.Tensor,
        *,
        num_extends: int,
        padding_index: int,
    ) -> None:
        """Count what the decode rows' targets accepted of their windows.

        A row that computed ``n`` rows and accepted ``a`` tokens (the bonus
        included) tried draft positions ``j < min(a, n - 1)`` and accepted
        those ``j < a - 1``.
        """
        bs = slots.shape[0]
        if num_extends >= bs:
            return
        rows = slice(num_extends, bs)
        decode_slots = slots[rows]
        live = decode_slots != padding_index
        accepted = accept_lengths[rows].to(torch.int64)[:, None]
        computed = self.verified[rows][:, None]
        positions = torch.arange(self.width - 1, device=slots.device)[None, :]
        tried = (positions < torch.minimum(accepted, computed - 1)) & live[:, None]
        hit = (positions < accepted - 1) & tried
        cell = (
            self.slot_source[decode_slots] * self.trials.shape[1]
            + self.slot_bucket[decode_slots]
        )[:, None] * (self.width - 1) + positions
        self.trials.view(-1).index_add_(
            0, cell.flatten(), tried.flatten().to(torch.int64)
        )
        self.accepts.view(-1).index_add_(
            0, cell.flatten(), hit.flatten().to(torch.int64)
        )
        self.rounds.add_(1)
        halve = torch.remainder(self.rounds, HALVING_ROUNDS) == 0
        self.trials.copy_(torch.where(halve, self.trials // 2, self.trials))
        self.accepts.copy_(torch.where(halve, self.accepts // 2, self.accepts))

    def assign(
        self,
        slots: torch.Tensor,
        sources: torch.Tensor,
        match_lengths: torch.Tensor,
        *,
        padding_index: int,
    ) -> None:
        """Record each row's new window: its source, bucket and slot confidences."""
        source = sources.to(torch.int64)
        bucket = self.length_buckets(match_lengths).to(torch.int64)
        rates = (self.accepts + 1).to(torch.float32) / (self.trials + 2).to(
            torch.float32
        )
        values = torch.cumprod(rates, dim=-1)[source, bucket]
        live = (slots != padding_index)[:, None]
        values = torch.where(live, values, -1.0)
        self.slot_source.index_copy_(0, slots, source)
        self.slot_bucket.index_copy_(0, slots, bucket)
        self.slot_values.index_copy_(0, slots, values)
        bs = slots.shape[0]
        self.row_values[:bs].copy_(torch.where(live, values, 0.0))
        self.row_values[bs:].zero_()

    # ------------------------------------------------------------------
    # The packed forward
    # ------------------------------------------------------------------

    def set_query_extent(self, num_tokens: int | None) -> None:
        self._query_tokens = num_tokens

    @contextmanager
    def target_forward(
        self, ctx, input_buffers, *, slots: torch.Tensor, padding_index: int
    ):
        """Pack the decode forward's inputs to the captured capacity, if smaller."""
        bs = ctx.bs
        native = bs * self.width
        q = self._query_tokens
        self.verified[:bs].fill_(self.width)
        if q is None or ctx.num_extends != 0 or q >= native:
            self._packed = None
            yield
            return
        values = self.slot_values[slots]
        values = torch.where((slots != padding_index)[:, None], values, -2.0)
        chosen = torch.zeros(
            bs * (self.width - 1), dtype=torch.int64, device=slots.device
        )
        chosen.index_fill_(
            0, torch.topk(values.flatten(), q - bs, sorted=False).indices, 1
        )
        counts = chosen.view(bs, self.width - 1).sum(dim=1) + 1
        self.verified[:bs].copy_(counts)
        starts = torch.cumsum(counts, dim=0) - counts
        request = torch.repeat_interleave(
            torch.arange(bs, device=slots.device), counts, output_size=q
        )
        column = torch.arange(q, device=slots.device) - starts[request]
        rows = request * self.width + column
        # Native rows keep a finite logit: a dropped row reads its request's
        # last computed row.
        native_index = torch.arange(native, device=slots.device)
        last = torch.minimum(
            native_index % self.width, (counts - 1)[native_index // self.width]
        )
        self._fill = starts[native_index // self.width] + last
        packed = PackedDecodeRows(rows=rows, fill=self._fill, native_tokens=native)
        self._saved = []
        for view in (
            input_buffers.input_ids_buf[:native],
            input_buffers.positions_buf[:native],
        ):
            saved = view.clone()
            self._saved.append((view, saved))
            view[:q].copy_(saved.index_select(0, rows))
        mrope = input_buffers.mrope_positions_buf[:, :native]
        saved = mrope.clone()
        self._saved.append((mrope, saved))
        mrope[:, :q].copy_(saved.index_select(1, rows))
        original_tokens, original_global = ctx.input_num_tokens, ctx.global_num_tokens
        ctx.input_num_tokens = q
        if original_global is not None:
            ctx.global_num_tokens = [q] * len(original_global)
        ctx.packed_decode = packed
        self._packed = packed
        try:
            yield
        finally:
            ctx.input_num_tokens = original_tokens
            ctx.global_num_tokens = original_global
            ctx.packed_decode = None
            for view, saved in self._saved:
                view.copy_(saved)
            self._saved = []

    def unpack(self, logits_output):
        """The packed forward's outputs on the native rows."""
        if self._packed is None:
            return logits_output
        logits = logits_output.next_token_logits
        if logits is not None:
            native = self._packed.native_tokens
            if (
                self._native_logits is None
                or self._native_logits.shape[0] < native
                or self._native_logits.shape[1:] != logits.shape[1:]
                or self._native_logits.dtype != logits.dtype
            ):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "the native logits buffer must exist before graph capture"
                    )
                self._native_logits = logits.new_zeros(
                    (self.verified.shape[0] * self.width, *logits.shape[1:])
                )
            out = self._native_logits[:native]
            # Only the computed rows: a dropped row is never accepted from.
            out.index_copy_(0, self._packed.rows, logits)
            logits_output.next_token_logits = out
        for name in ("next_token_ids", "hidden_states"):
            value = getattr(logits_output, name)
            if value is not None:
                setattr(logits_output, name, value.index_select(0, self._fill))
        return logits_output

    def cut_accepts(
        self, accept_lengths: torch.Tensor, *, num_extends: int, bs: int
    ) -> None:
        """Accept at most the rows each request computed."""
        if self._packed is None:
            return
        rows = slice(num_extends, bs)
        accept_lengths[rows] = torch.minimum(
            accept_lengths[rows], self.verified[rows].to(accept_lengths.dtype)
        )
        self._packed = None
