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


def _prepare_params(backend: TritonFullSamplingBackend, params) -> None:
    for index, sp in enumerate(params):
        sp.resolve_seed(f"r{index}")
        sp.normalize(None)
    backend.prepare_step(
        admission_ids=list(range(len(params))),
        request_pool_indices=SLOTS[: len(params)],
        sampling_params_list=params,
        num_tokens_per_req=N,
    )


def _packed(logits: torch.Tensor, lengths: list[int]):
    """Each request's first ``lengths[i]`` rows, back to back, and their CSR."""
    rows = logits.view(len(lengths), N, -1)
    packed = torch.cat([rows[i, :n] for i, n in enumerate(lengths)])
    csr = torch.tensor([0, *lengths], device="cuda").cumsum(0).to(torch.int32)
    return packed.contiguous(), csr


def _verify(backend, logits, info, candidates, csr=None):
    predict, length = backend.verify(
        LogitsProcessorOutput(next_token_logits=logits.clone()),
        info,
        candidates,
        tree=None,
        query_start_loc=csr,
    )
    bs = candidates.shape[0]
    index = backend._accept_index_buf[: bs * N].view(bs, N)
    return predict.view(bs, N).clone(), length.clone(), index.clone()


def test_all_greedy_batch_takes_the_argmax_route_and_skips_block_verification():
    gen = torch.Generator(device="cuda").manual_seed(5)
    backend = _backend()
    greedy = [SamplingParams(temperature=0.0) for _ in SLOTS]
    _prepare_params(backend, greedy)
    state = _state(gen)
    backend.bind_block_verify(state)
    assert backend.cuda_graph_replay_variant(N) == "triton_full_argmax"
    # Block verification keeps the argmax graph, the native-width no-filter
    # graph and the default graph only.
    assert backend.cuda_graph_capture_variants(N) == (
        "triton_full_argmax",
        "triton_full_no_filter",
    )
    assert backend.cuda_graph_native_width_variants() == {
        "triton_full_no_filter": "default"
    }
    logits, candidates = _inputs(gen)
    info = _info(backend)
    # The argmax rows are the top-k = 1 Gumbel route's draw on the same logits.
    from tokenspeed.runtime.sampling.backends.triton import (
        _SAMPLE_ROUTE_GUMBEL_TOP_K,
    )

    out = torch.empty(len(SLOTS) * N, dtype=torch.int32, device="cuda")
    pool = backend._req_pool_indices_for_kernels(info.req_pool_indices, len(SLOTS))
    offsets = backend._prepare_sampling_offsets(info)
    argmax = backend._gumbel_sample_full_logits(
        logits.clone(), pool, offsets, out.clone(), num_tokens_per_req=N
    ).clone()
    assert torch.equal(argmax.long(), logits.argmax(-1))
    route = backend._sample_route
    backend._sample_route = _SAMPLE_ROUTE_GUMBEL_TOP_K
    backend._full_has_min_p = False
    topk = backend._gumbel_sample_full_logits(
        logits.clone(), pool, offsets, out.clone(), num_tokens_per_req=N
    )
    backend._sample_route = route
    assert torch.equal(argmax, topk)
    # No block verification draws coins: the device generator is untouched.
    before = torch.cuda.get_rng_state()
    _verify(backend, logits, info, candidates)
    assert torch.equal(before, torch.cuda.get_rng_state())


def test_adaptive_profile_times_the_argmax_variant_only_with_block_verification():
    backend = _backend()
    _prepare(backend)
    assert backend.cuda_graph_profile_variant() == "default"
    backend.bind_block_verify(_state(torch.Generator(device="cuda").manual_seed(13)))
    assert backend.cuda_graph_profile_variant() == "triton_full_argmax"
    assert backend.cuda_graph_profile_variant() in backend.cuda_graph_capture_variants(
        N
    )


def test_a_sampled_request_keeps_block_verification_in_the_default_variant():
    backend = _backend()
    _prepare_params(
        backend,
        [SamplingParams(temperature=0.0), SamplingParams(temperature=1.0)],
    )
    assert backend.cuda_graph_replay_variant(N) != "triton_full_argmax"
    backend.bind_block_verify(_state(torch.Generator(device="cuda").manual_seed(6)))
    assert backend.cuda_graph_replay_variant(N) == "default"


def test_unfiltered_sampled_batch_replays_the_native_width_no_filter_variant():
    backend = _backend()
    _prepare_params(backend, [SamplingParams(temperature=1.0) for _ in SLOTS])
    backend.bind_block_verify(_state(torch.Generator(device="cuda").manual_seed(7)))
    assert backend.cuda_graph_replay_variant(N) == "triton_full_no_filter"
    # A filter on one request leaves it to the default variant.
    backend = _backend()
    backend.bind_block_verify(_state(torch.Generator(device="cuda").manual_seed(8)))
    _prepare_params(
        backend,
        [SamplingParams(temperature=1.0)] * (len(SLOTS) - 1)
        + [SamplingParams(temperature=1.0, top_p=0.9)],
    )
    assert backend.cuda_graph_replay_variant(N) == "default"
    # Without block verification no variant is native-width only.
    assert _backend().cuda_graph_native_width_variants() == {}


def test_no_filter_variant_verifies_like_the_default_variant():
    """The no-filter graph is the default graph's work for an unfiltered batch."""
    gen = torch.Generator(device="cuda").manual_seed(15)
    backend = _backend()
    _prepare_params(backend, [SamplingParams(temperature=1.0) for _ in SLOTS])
    backend.bind_block_verify(_state(gen))
    logits, candidates = _inputs(gen)
    info = _info(backend)
    assert backend.cuda_graph_replay_variant(N) == "triton_full_no_filter"
    torch.cuda.manual_seed(21)
    no_filter = _verify(backend, logits, info, candidates)
    backend.prepare_capture_variant(len(SLOTS), N, "default")
    torch.cuda.manual_seed(21)
    generic = _verify(backend, logits, info, candidates)
    for a, b in zip(no_filter, generic):
        assert torch.equal(a, b)


def test_packed_exact_match_verify_is_the_native_verify_cut_at_the_computed_rows():
    gen = torch.Generator(device="cuda").manual_seed(8)
    backend = _backend()
    _prepare(backend)
    logits, candidates = _inputs(gen)
    info = _info(backend)
    # The last request computed no row at all (graph padding).
    lengths = [5, 3, 1, 2, 0]
    want_predict, want_length, _ = _verify(backend, logits, info, candidates)
    packed, csr = _packed(logits, lengths)
    got_predict, got_length, got_index = _verify(backend, packed, info, candidates, csr)
    for row, computed in enumerate(lengths):
        accepted = min(int(want_length[row]), computed)
        assert int(got_length[row]) == accepted
        assert torch.equal(got_predict[row, :accepted], want_predict[row, :accepted])
        assert (got_index[row, :accepted] >= 0).all()
        assert (got_index[row, accepted:] == -1).all()
        assert (got_predict[row, computed:] == 0).all()


def test_packed_block_verify_never_runs_past_the_computed_rows():
    gen = torch.Generator(device="cuda").manual_seed(9)
    backend = _backend()
    _prepare_params(
        backend, [SamplingParams(temperature=1.0, min_p=0.1) for _ in SLOTS]
    )
    backend.bind_block_verify(_state(gen))
    assert backend.cuda_graph_replay_variant(N) == "default"
    logits, candidates = _inputs(gen)
    info = _info(backend)
    # Full-width packed rows are the native window: same draws, same outcome.
    torch.cuda.manual_seed(11)
    want = _verify(backend, logits, info, candidates)
    packed, csr = _packed(logits, [N] * len(SLOTS))
    torch.cuda.manual_seed(11)
    got = _verify(backend, packed, info, candidates, csr)
    for a, b in zip(want, got):
        assert torch.equal(a, b)
    lengths = [5, 3, 1, 2, 0]
    for seed in range(20):
        packed, csr = _packed(logits, lengths)
        torch.cuda.manual_seed(seed)
        predict, length, index = _verify(backend, packed, info, candidates, csr)
        for row, computed in enumerate(lengths):
            assert int(length[row]) <= computed
            assert (index[row, : int(length[row])] >= 0).all()
            assert (index[row, int(length[row]) :] == -1).all()
            assert (predict[row, computed:] == 0).all()


def test_packed_verify_refuses_what_it_cannot_serve():
    gen = torch.Generator(device="cuda").manual_seed(10)
    backend = _backend()
    _prepare(backend)
    logits, candidates = _inputs(gen)
    info = _info(backend)
    packed, csr = _packed(logits, [N] * len(SLOTS))
    info.vocab_mask = torch.zeros(len(SLOTS) * N, 16, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="packed verification"):
        _verify(backend, packed, info, candidates, csr)


def test_block_verify_of_a_shorter_window_is_a_block_verify_of_a_shorter_block():
    from tokenspeed.runtime.sampling.block_verify import block_verify_chain

    torch.manual_seed(0)
    rows, vocab, steps, k = 40000, 6, 4, 2
    n = steps + 1
    target = torch.randn(n, vocab, device="cuda") * 1.5
    draft = torch.randn(steps, vocab, device="cuda") * 1.5
    drafts = torch.randint(vocab, (steps,), device="cuda", dtype=torch.int32)
    candidates = torch.cat([torch.zeros(1, device="cuda", dtype=torch.int32), drafts])
    temperature = torch.ones(rows, device="cuda")

    def run(t, d, c, lengths):
        m = c.numel()
        predict = torch.zeros(rows * m, dtype=torch.int32, device="cuda")
        index = torch.full((rows, m), -1, dtype=torch.int32, device="cuda")
        length = torch.zeros(rows, dtype=torch.int32, device="cuda")
        block_verify_chain(
            t.repeat(rows, 1),
            d.expand(rows, -1, -1),
            c.expand(rows, -1).contiguous(),
            temperature,
            predict,
            index,
            length,
            lengths,
        )
        cells = (
            length.long() * vocab
            + predict.view(rows, m)[
                torch.arange(rows, device="cuda"), length.long()
            ].long()
        )
        return torch.bincount(cells, minlength=(m) * vocab).float() / rows

    # Rows past the computed ones are never read: scramble them.
    scrambled = target.clone()
    scrambled[k + 1 :] = torch.randn(n - k - 1, vocab, device="cuda") * 3
    cut = run(
        scrambled,
        draft,
        candidates,
        torch.full((rows,), k + 1, dtype=torch.int32, device="cuda"),
    )
    reference = run(target[: k + 1], draft[:k], candidates[: k + 1], None)
    assert (cut[: (k + 1) * vocab] - reference[: (k + 1) * vocab]).abs().max() < 0.02
    assert cut[(k + 1) * vocab :].sum() == 0


def _block_tokens(base, anchors, embedding, projection, sampling):
    """A whole single-rank block through the real block-step kernels."""
    from tokenspeed_kernel.ops.sampling.triton.dspark_block import (
        dspark_block_candidate_tiles,
        dspark_block_greedy_resolve,
        dspark_block_greedy_step,
    )

    rows, block, vocab = base.shape
    tiles = dspark_block_candidate_tiles(vocab)
    slots = torch.empty(2, 1, rows, tiles, dtype=torch.int64, device="cuda")
    out = torch.zeros(rows, block, dtype=torch.int32, device="cuda")
    for step in range(block):
        dspark_block_greedy_step(
            base,
            step,
            anchors,
            slots[(step - 1) % 2],
            embedding,
            projection,
            0,
            vocab,
            slots[step % 2][0],
            out,
            sampling,
        )
    dspark_block_greedy_resolve(slots[(block - 1) % 2], out, block - 1)
    return out


def test_coupled_draft_proposes_the_argmax_block_for_greedy_requests():
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        coupled_draft_temperatures,
    )

    gen = torch.Generator(device="cuda").manual_seed(12)
    backend = _backend()
    params = [SamplingParams(temperature=0.0) for _ in range(3)] + [
        SamplingParams(temperature=1.0) for _ in range(2)
    ]
    _prepare_params(backend, params)
    pools = backend.coupled_draft_pools()
    slots = torch.tensor(SLOTS, device="cuda")
    temperatures = coupled_draft_temperatures(pools, slots, 1.0)
    # Greedy requests are stored at temperature 1 with top_k 1.
    assert torch.equal(
        pools.temperature.index_select(0, slots), torch.ones(5, device="cuda")
    )
    assert (temperatures[:3] < 1e-18).all() and (temperatures[3:] == 1.0).all()

    rows, block = len(SLOTS), N - 1
    base = torch.randn(rows, block, VOCAB, device="cuda", generator=gen) * 3
    embedding = torch.randn(VOCAB, 16, device="cuda", generator=gen).bfloat16()
    projection = torch.randn(VOCAB, 16, device="cuda", generator=gen).bfloat16()
    anchors = torch.randint(VOCAB, (rows,), device="cuda", generator=gen)
    greedy = _block_tokens(base, anchors, embedding, projection, None)
    seeds = pools.seed.index_select(0, slots)
    positions = torch.arange(100, 100 + rows, device="cuda", dtype=torch.int64)
    coupled = _block_tokens(
        base, anchors, embedding, projection, (seeds, temperatures, positions)
    )
    assert torch.equal(coupled[:3], greedy[:3])
    # Temperature 1 rows really sample: at the old temperature the greedy rows
    # would not propose the argmax block either.
    old = _block_tokens(
        base,
        anchors,
        embedding,
        projection,
        (seeds, pools.temperature.index_select(0, slots), positions),
    )
    assert not torch.equal(old, greedy)


def test_fused_block_verify_equals_the_torch_verifier_for_a_fixed_seed(monkeypatch):
    """Same generator state and chunking: the fused kernel emits the torch tokens."""
    from tokenspeed.runtime.sampling import block_verify as bv

    gen = torch.Generator(device="cuda").manual_seed(3)
    bs, n = len(SLOTS), N
    state = _state(gen)
    slots = torch.tensor(SLOTS, device="cuda")
    target = torch.randn(bs * n, VOCAB, device="cuda", generator=gen) * 2
    q = torch.softmax(
        bv.draft_logits(
            state, slots, torch.zeros(bs, n, dtype=torch.int32, device="cuda")
        ),
        -1,
    )
    drafts = torch.multinomial(q.view(-1, VOCAB), 1, generator=gen).view(bs, n - 1)
    candidates = torch.cat(
        [torch.zeros(bs, 1, device="cuda", dtype=torch.long), drafts], 1
    ).to(torch.int32)
    temperature = torch.full((bs,), 0.8, device="cuda")
    outs = []
    for fused in (False, True):
        monkeypatch.setattr(bv, "_BLOCK_VERIFY_FUSED", fused)
        monkeypatch.setattr(bv, "_BLOCK_VERIFY_FUSED_CHUNK", 2)
        predict = torch.zeros(bs * n, dtype=torch.int32, device="cuda")
        index = torch.full((bs, n), -1, dtype=torch.int32, device="cuda")
        length = torch.zeros(bs, dtype=torch.int32, device="cuda")
        torch.manual_seed(11)
        bv.block_verify_chain_chunked(
            state, slots, target, candidates, temperature, predict, index, length, 2
        )
        outs.append((predict.clone(), index.clone(), length.clone()))
    for want, got in zip(*outs):
        assert torch.equal(want, got)
