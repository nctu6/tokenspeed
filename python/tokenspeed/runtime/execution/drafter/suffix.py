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

"""Suffix decoding: model-free drafts copied from earlier text.

Each round the drafter matches the newest tokens of a request against two
sources and copies what followed the longest match:

* the request's own history (prompt and output so far), kept in the
  executor's request-token history rows, which the control plane seeds on
  admission, prefix hits and restores and this drafter extends every round;
* a corpus of the responses of finished requests: a token ring on the
  device, indexed by hashes of the last 4 and the last 2 tokens.

Everything runs on the device without a host sync, so the drafter records
into the decode graph with the target, and every TP rank keeps the same
corpus without a collective (``tokenspeed_kernel.ops.sampling.suffix``).
The verify window has the fixed width ``--speculative-num-draft-tokens``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling.suffix import (
    SUFFIX_SOURCES,
    suffix_append_history,
    suffix_corpus_index,
    suffix_ingest,
    suffix_match_history,
    suffix_propose,
)
from typing_extensions import override

from tokenspeed.runtime.execution.drafter.adaptive_verify import AdaptiveVerifier
from tokenspeed.runtime.execution.drafter.base import BaseDrafter
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.utils.server_args import ServerArgs


# Prompt tokens ingested before each response, as vLLM does: the chat
# template's assistant header lets the next response's first tokens match.
INGEST_CONTEXT = 3


@dataclass(frozen=True)
class SuffixDecodingConfig:
    """Suffix-decoding options (``--suffix-decoding-*``).

    Attributes:
        max_depth: Longest suffix matched, in tokens.
        corpus_tokens: Tokens the cross-request corpus ring holds; 0 matches
            each request's own history only.
        adaptive_verification: Verify only the draft slots worth their cost
            (``adaptive_verify.py``); False verifies every window whole.
    """

    max_depth: int
    corpus_tokens: int
    adaptive_verification: bool

    @staticmethod
    def from_server_args(server_args: ServerArgs) -> SuffixDecodingConfig | None:
        """The options of a SUFFIX launch, None for any other algorithm."""
        if server_args.speculative_algorithm != "SUFFIX":
            return None
        return SuffixDecodingConfig(
            max_depth=server_args.suffix_decoding_max_tree_depth,
            corpus_tokens=server_args.suffix_decoding_corpus_tokens,
            adaptive_verification=server_args.suffix_decoding_adaptive_verification,
        )


class SuffixDrafter(BaseDrafter):
    """Draft each request's next tokens from its history and a shared corpus."""

    # The history rows belong to RuntimeStates (token-derived there); the
    # response start and the ingest flag are exported below.
    token_derived_slot_state: tuple[str, ...] = ()
    constant_slot_state: tuple[str, ...] = ()

    def __init__(
        self,
        spec_num_tokens: int,
        spec_num_steps: int | None = None,
        draft_model_runner=None,
        runtime_states=None,
        input_buffers=None,
        attn_backend=None,
        token_to_kv_pool=None,
        vocab_size: int | None = None,
        *,
        config: SuffixDecodingConfig,
    ) -> None:
        super().__init__(
            spec_num_tokens,
            spec_num_steps,
            draft_model_runner,
            runtime_states=runtime_states,
            input_buffers=input_buffers,
            attn_backend=attn_backend,
            token_to_kv_pool=token_to_kv_pool,
            vocab_size=vocab_size,
        )
        if spec_num_tokens <= 1:
            raise ValueError("SUFFIX drafting requires at least two verify tokens")
        if draft_model_runner is not None:
            raise ValueError("SUFFIX drafting must not load a draft model")
        if runtime_states is None or input_buffers is None:
            raise ValueError("SUFFIX drafting requires runtime and input buffers")
        if runtime_states.request_token_history_ids is None:
            raise ValueError(
                "SUFFIX drafting reads the request-token history; the executor "
                "must allocate it"
            )
        self.config = config
        device = runtime_states.valid_cache_lengths.device
        pool_rows = runtime_states.valid_cache_lengths.shape[0]
        max_bs = input_buffers.max_bs
        # Per slot: where the response starts in the history row, and whether
        # the request is already in the corpus (1 for a slot never admitted).
        self.response_start = torch.zeros(pool_rows, dtype=torch.int32, device=device)
        self.ingested = torch.ones(pool_rows, dtype=torch.int8, device=device)
        # Per batch row, rewritten every round.
        self.history_lengths = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self.best_keys = torch.full((max_bs,), -1, dtype=torch.int64, device=device)
        self.match_lengths = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self.sources = torch.zeros(max_bs, dtype=torch.int8, device=device)
        self.draft_lengths = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self.ingest_starts = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self.ingest_lengths = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self.window = torch.zeros(
            (max_bs, spec_num_tokens), dtype=torch.int32, device=device
        )
        corpus_tokens = config.corpus_tokens
        self.corpus_tokens = torch.zeros(
            corpus_tokens, dtype=torch.int32, device=device
        )
        self.corpus_index = (
            suffix_corpus_index(corpus_tokens, device)
            if corpus_tokens
            else torch.empty((2, 0, 1), dtype=torch.int64, device=device)
        )
        # Ring positions written and documents ingested.
        self.corpus_counts = torch.zeros(2, dtype=torch.int64, device=device)
        self.adaptive: AdaptiveVerifier | None = (
            AdaptiveVerifier(
                width=spec_num_tokens,
                num_sources=len(SUFFIX_SOURCES),
                pool_rows=pool_rows,
                max_bs=max_bs,
                device=device,
            )
            if config.adaptive_verification
            else None
        )

    @override
    def idle_forward_global_num_tokens(
        self,
        global_num_tokens: list[int],
        global_bs: list[int],
        *,
        global_num_decodes: list[int],
    ) -> list[list[int]]:
        del global_num_tokens, global_bs, global_num_decodes
        return []

    @override
    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        rows = [self.response_start[slot], self.ingested[slot]]
        if self.adaptive is not None:
            # The pending window's source and slot confidences.
            adaptive = self.adaptive
            rows += [
                adaptive.slot_source[slot],
                adaptive.slot_bucket[slot],
                adaptive.slot_drafts[slot],
                adaptive.slot_values[slot],
            ]
        return rows

    # ------------------------------------------------------------------
    # Adaptive verification (adaptive_verify.py)
    # ------------------------------------------------------------------

    @override
    def decode_graph_query_capacities(self, bs: int) -> tuple[int, ...]:
        if self.adaptive is None:
            return super().decode_graph_query_capacities(bs)
        return self.adaptive.capacities(bs)

    @override
    def prepare_decode_graph_token_capture_layout(
        self, *, bs: int, query_tokens: int
    ) -> None:
        if self.adaptive is None:
            super().prepare_decode_graph_token_capture_layout(
                bs=bs, query_tokens=query_tokens
            )
        elif query_tokens not in self.adaptive.capacities(bs):
            raise ValueError(f"no {query_tokens}-token capacity at batch {bs}")

    @override
    def prepare_decode_graph_token_layout(
        self, ctx: ForwardContext, *, actual_bs: int, padded_bs: int
    ) -> int:
        if self.adaptive is None:
            return super().prepare_decode_graph_token_layout(
                ctx, actual_bs=actual_bs, padded_bs=padded_bs
            )
        return self.adaptive.choose(live_bs=actual_bs, graph_bs=padded_bs)

    @override
    def set_decode_graph_query_extent(self, num_tokens: int | None) -> None:
        if self.adaptive is not None:
            self.adaptive.set_query_extent(num_tokens)

    @override
    def target_forward_context(self, ctx: ForwardContext):
        if self.adaptive is None:
            return super().target_forward_context(ctx)
        ib = self.input_buffers
        return self.adaptive.target_forward(
            ctx,
            ib,
            slots=ib.state_write_req_pool_indices_buf[: ctx.bs],
            padding_index=ib.state_write_padding_pool_index,
        )

    @override
    def finish_target_forward(self, ctx: ForwardContext, logits_output):
        if self.adaptive is None:
            return logits_output
        return self.adaptive.unpack(logits_output)

    @override
    def verify_query_start_loc(self, ctx: ForwardContext) -> torch.Tensor | None:
        if self.adaptive is None:
            return None
        return self.adaptive.packed_query_start_loc()

    @override
    def rewrite_verify_outputs(
        self,
        ctx: ForwardContext,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> None:
        if self.adaptive is not None:
            self.adaptive.finish_verify()

    @override
    def replay_decode_graph(
        self, graph: torch.cuda.CUDAGraph, *, bs: int, graph_bs: int
    ) -> None:
        if self.adaptive is None:
            super().replay_decode_graph(graph, bs=bs, graph_bs=graph_bs)
        else:
            self.adaptive.replay(graph)

    @override
    def finish_round(self, ctx: ForwardContext, graph_bs: int | None) -> None:
        # A prefill-only round drafted only its new requests' first windows,
        # not the decode batch the next budgets size: the summary keeps the
        # last round that had decodes.
        if self.adaptive is not None and ctx.num_extends < ctx.bs:
            self.adaptive.record_summary(ctx.bs)

    @override
    def warmup_extend(self, num_tokens: int) -> None:
        # One padding row compiles every op before serving starts; it writes
        # only the padding slot's rows.
        del num_tokens
        ib = self.input_buffers
        padding = ib.state_write_padding_pool_index
        slots = torch.full((1,), padding, dtype=torch.int64, device=self.window.device)
        self._draft(
            slots,
            output_tokens=self.history_lengths[:0],
            accept_lengths=self.history_lengths[:1],
            num_extends=0,
            num_prefill_outputs=0,
        )

    def _draft(
        self,
        slots: torch.Tensor,
        *,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
        num_extends: int,
        num_prefill_outputs: int,
    ) -> torch.Tensor:
        bs = slots.shape[0]
        ib = self.input_buffers
        states = self.runtime_states
        history = states.request_token_history_ids
        padding = ib.state_write_padding_pool_index
        rows = slice(0, bs)
        if self.adaptive is not None:
            self.adaptive.learn(
                slots,
                accept_lengths,
                num_extends=num_extends,
                padding_index=padding,
            )
        suffix_append_history(
            slots,
            states.valid_cache_lengths,
            ib.input_ids_buf,
            ib.input_start_offsets_buf[: bs + 1],
            ib.input_lengths_buf[:bs],
            output_tokens,
            accept_lengths,
            history,
            self.history_lengths[rows],
            self.best_keys[rows],
            self.response_start,
            self.ingested,
            num_extends=num_extends,
            num_prefill_outputs=num_prefill_outputs,
            # Only decode rows read it; one value keeps one compiled kernel.
            decode_width=self.spec_num_tokens,
            padding_index=padding,
        )
        suffix_match_history(
            slots,
            history,
            self.history_lengths[rows],
            self.best_keys[rows],
            max_depth=self.config.max_depth,
            padding_index=padding,
        )
        suffix_propose(
            slots,
            history,
            self.history_lengths[rows],
            self.best_keys[rows],
            self.corpus_tokens,
            self.corpus_index,
            self.corpus_counts,
            states.stopped,
            self.response_start,
            self.ingested,
            self.window[rows],
            self.match_lengths[rows],
            self.sources[rows],
            self.draft_lengths[rows],
            self.ingest_starts[rows],
            self.ingest_lengths[rows],
            max_depth=self.config.max_depth,
            ingest_context=INGEST_CONTEXT,
            padding_index=padding,
        )
        suffix_ingest(
            slots,
            history,
            self.ingest_starts[rows],
            self.ingest_lengths[rows],
            self.corpus_tokens,
            self.corpus_index,
            self.corpus_counts,
            padding_index=padding,
        )
        if self.adaptive is not None:
            self.adaptive.assign(
                slots,
                self.sources[rows],
                self.match_lengths[rows],
                self.draft_lengths[rows],
                padding_index=padding,
            )
        return self.window[rows]

    @override
    @nvtx_range("drafter", color="purple")
    def run(
        self,
        base_ctx: ForwardContext,
        logits_output: LogitsProcessorOutput,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> torch.Tensor:
        del logits_output
        layout = base_ctx.output_layout
        if layout.num_decodes and layout.decode_width != self.spec_num_tokens:
            raise ValueError(
                f"SUFFIX drafts {self.spec_num_tokens}-token windows, the batch "
                f"verifies {layout.decode_width}"
            )
        # State-write slots: graph padding rows carry the padding slot.
        slots = self.input_buffers.state_write_req_pool_indices_buf[: base_ctx.bs]
        return self._draft(
            slots,
            output_tokens=output_tokens,
            accept_lengths=accept_lengths,
            num_extends=layout.num_extends,
            num_prefill_outputs=layout.num_prefill_outputs,
        )

    @override
    def draft(self, *args, **kwargs) -> torch.Tensor | None:
        del args, kwargs
        raise RuntimeError("SuffixDrafter generates candidates through run()")
