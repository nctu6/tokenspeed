"""DSpark block verification on the triton_full sampler.

``--dsv41-dspark-block-verify`` verifies a drafted block jointly against the q
the drafter recorded per request slot. Rows whose requests it cannot serve
keep the exact-match verify: a slot whose recorded q does not belong to its
candidates (``valid`` is 0, the first round after a prefill), greedy requests,
and requests with top-k / top-p / min-p. Real backend, real kernels.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed_kernel.ops.sampling.triton import (  # noqa: E402
    verify_chain_target_sampled,
)

from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.triton_full import (  # noqa: E402
    TritonFullSamplingBackend,
)
from tokenspeed.runtime.sampling.block_verify import (  # noqa: E402
    DSparkBlockVerifyState,
    block_verify_chain_chunked,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (  # noqa: E402
    SamplingBatchInfo,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")

POOL, VOCAB, N, RANK = 8, 512, 5, 4
SLOTS = [1, 2, 3, 4, 5]


def _backend() -> TritonFullSamplingBackend:
    return TritonFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=len(SLOTS),
            max_draft_tokens_per_req=N,
            max_req_pool_size=POOL,
            vocab_size=VOCAB,
            device="cuda",
        )
    )


def _state(gen: torch.Generator) -> DSparkBlockVerifyState:
    return DSparkBlockVerifyState(
        pool=torch.randn(POOL + 1, N - 1, VOCAB, device="cuda", generator=gen),
        embedding=torch.randn(VOCAB, RANK, device="cuda", generator=gen),
        projection=torch.randn(VOCAB, RANK, device="cuda", generator=gen),
        num_valid=VOCAB,
        tp_size=1,
        tp_group=None,
        valid=torch.ones(POOL + 1, dtype=torch.int32, device="cuda"),
    )


def _prepare(backend: TritonFullSamplingBackend) -> None:
    params = [
        SamplingParams(temperature=1.0),  # block verified
        SamplingParams(temperature=1.0),  # its slot's q is stale (valid 0)
        SamplingParams(temperature=1.0, top_k=5),
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_p=0.9),
    ]
    for index, sp in enumerate(params):
        sp.resolve_seed(f"r{index}")
        sp.normalize(None)
    backend.prepare_step(
        admission_ids=list(range(len(params))),
        request_pool_indices=SLOTS,
        sampling_params_list=params,
        num_tokens_per_req=N,
    )


def _inputs(gen: torch.Generator):
    bs = len(SLOTS)
    logits = torch.randn(bs * N, VOCAB, device="cuda", generator=gen) * 2
    candidates = torch.randint(VOCAB, (bs, N), device="cuda", generator=gen)
    return logits, candidates


def _info(backend) -> SamplingBatchInfo:
    return SamplingBatchInfo(
        req_pool_indices=torch.tensor(SLOTS, dtype=torch.int64, device="cuda"),
        valid_cache_lengths=torch.arange(
            100, 100 + POOL + 1, dtype=torch.int32, device="cuda"
        ),
        vocab_size=VOCAB,
    )


def _references(backend, state, logits, candidates, info):
    bs = len(SLOTS)
    slots = info.req_pool_indices
    block_predict = torch.full((bs * N,), -1, dtype=torch.int32, device="cuda")
    block_index = torch.full((bs, N), -1, dtype=torch.int32, device="cuda")
    block_length = torch.zeros(bs, dtype=torch.int32, device="cuda")
    # Block verification draws its coins from the device generator.
    torch.cuda.manual_seed(7)
    block_verify_chain_chunked(
        state,
        slots,
        logits.clone(),
        candidates.to(torch.int32),
        backend._temperature_pool.index_select(0, slots),
        block_predict,
        block_index,
        block_length,
        16,
    )
    exact_predict = torch.full((bs * N,), -1, dtype=torch.int32, device="cuda")
    exact_index = torch.full((bs, N), -1, dtype=torch.int32, device="cuda")
    exact_length = torch.zeros(bs, dtype=torch.int32, device="cuda")
    sampled = backend._gumbel_sample_full_logits(
        logits.clone(),
        backend._req_pool_indices_for_kernels(slots, bs),
        backend._prepare_sampling_offsets(info),
        torch.empty_like(backend._gumbel_verify_out[: bs * N]),
        num_tokens_per_req=N,
    )
    verify_chain_target_sampled(
        predicts=exact_predict,
        accept_index=exact_index,
        accept_token_num=exact_length,
        candidates=candidates.to(torch.int32),
        target_sampled=sampled,
        write_rejected_targets=False,
    )
    return (
        (block_predict.view(bs, N), block_index, block_length),
        (exact_predict.view(bs, N), exact_index, exact_length),
    )


def test_verify_merges_block_rows_with_exact_match_rows():
    gen = torch.Generator(device="cuda").manual_seed(3)
    backend = _backend()
    _prepare(backend)
    state = _state(gen)
    state.valid[SLOTS[1]] = 0
    backend.bind_block_verify(state)
    logits, candidates = _inputs(gen)
    info = _info(backend)
    block, exact = _references(backend, state, logits, candidates, info)

    torch.cuda.manual_seed(7)
    predict, accept_length = backend.verify(
        LogitsProcessorOutput(next_token_logits=logits.clone()),
        info,
        candidates,
        tree=None,
    )

    bs = len(SLOTS)
    got_index = backend._accept_index_buf[: bs * N].view(bs, N)
    use_block = [True, False, False, False, False]
    for row, uses_block in enumerate(use_block):
        want_predict, want_index, want_length = block if uses_block else exact
        live = want_index[row] >= 0
        assert int(accept_length[row]) == int(want_length[row]) + 1
        assert torch.equal(got_index[row], want_index[row])
        assert torch.equal(predict.view(bs, N)[row][live], want_predict[row][live])
    # The merge matters: block verification disagrees with exact match on the
    # rows that were routed away from it (same seed, same inputs).
    assert any(
        not torch.equal(block[1][row], exact[1][row])
        or int(block[2][row]) != int(exact[2][row])
        for row in range(1, bs)
    )


def test_bind_refuses_state_without_validity_flags():
    gen = torch.Generator(device="cuda").manual_seed(4)
    backend = _backend()
    state = _state(gen)
    state.valid = None
    with pytest.raises(ValueError, match="validity"):
        backend.bind_block_verify(state)


def test_coupled_draft_pools_are_the_verifier_pools():
    # The coupled draft keys its noise by these exact tensors.
    backend = _backend()
    _prepare(backend)
    pools = backend.coupled_draft_pools()
    assert pools.seed is backend._seed_pool
    assert pools.temperature is backend._temperature_pool
    assert pools.top_k is backend._top_k_pool
    assert pools.top_p is backend._top_p_pool
