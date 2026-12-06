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
"""Packed verification on the FlashInfer backend: a request that computed the
first ``n`` rows of its window emits what a native verify of that shorter
window emits."""

import pytest
import torch

from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.greedy import verify_packed_chain_greedy
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="FlashInfer chain kernels need CUDA"
)

# The fused top-k renorm kernel needs a realistic vocabulary width.
POOL, VOCAB, BS, W = 8, 4096, 4, 4


def _backend():
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )

    return FlashInferSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=BS,
            max_draft_tokens_per_req=W,
            max_req_pool_size=POOL,
            vocab_size=VOCAB,
            device="cuda",
            spec_reject_draft_prob_threshold=1.0,
        )
    )


def _info(slots):
    return SamplingBatchInfo(
        req_pool_indices=torch.tensor(slots, dtype=torch.int64, device="cuda"),
        valid_cache_lengths=torch.zeros(POOL + 1, dtype=torch.int32, device="cuda"),
        draft_probs=None,
        vocab_size=VOCAB,
        device="cuda",
    )


def _prepare(backend, slots, temperature, step):
    params = [SamplingParams(temperature=temperature, seed=7 + s) for s in slots]
    backend.prepare_step([100 + s for s in slots], list(slots), params, W)


def _verify(backend, slots, logits, candidates, starts=None):
    kwargs = {} if starts is None else {"query_start_loc": starts}
    predict, lengths = backend.verify(
        LogitsProcessorOutput(next_token_logits=logits),
        _info(slots),
        candidates,
        tree=None,
        **kwargs,
    )
    return predict.view(len(slots), W).clone(), lengths.clone()


def _window(counts, seed):
    """Candidates whose drafts the target accepts (greedy) up to a random point."""
    gen = torch.Generator().manual_seed(seed)
    # Peaked rows, so sampled drafts are accepted often enough to test.
    native = (8 * torch.randn(BS * W, VOCAB, generator=gen)).cuda()
    target = native.argmax(-1).view(BS, W).cpu()
    candidates = torch.randint(0, VOCAB, (BS, W), generator=gen)
    for r in range(BS):
        keep = int(torch.randint(0, W, (1,), generator=gen))
        candidates[r, 1 : keep + 1] = target[r, :keep]
    # Drafters hand the verifier int32 token IDs.
    candidates = candidates.to(torch.int32).cuda()
    starts = [0]
    for n in counts:
        starts.append(starts[-1] + n)
    rows = torch.cat(
        [native[r * W : r * W + n] for r, n in enumerate(counts)]
        + [native[:2]]  # trailing graph padding rows
    )
    starts = torch.tensor(starts, dtype=torch.int64, device="cuda")
    return native, rows, candidates, starts


@pytest.mark.parametrize("seed", range(6))
def test_packed_greedy_rows_match_the_greedy_reference(seed):
    counts = [W, 1, 3, 0]
    native, packed, candidates, starts = _window(counts, seed)
    slots = [1, 2, 3, 4]
    backend = _backend()
    _prepare(backend, slots, 0.0, 0)
    predict, lengths = _verify(backend, slots, packed, candidates, starts)

    ref_predict = torch.empty(BS * W, dtype=torch.int32, device="cuda")
    ref_index = torch.empty((BS, W), dtype=torch.int32, device="cuda")
    ref_lengths = torch.empty(BS, dtype=torch.int32, device="cuda")
    verify_packed_chain_greedy(
        ref_predict,
        ref_index,
        ref_lengths,
        candidates,
        packed.argmax(-1),
        starts,
    )
    assert lengths.tolist() == ref_lengths.tolist()
    for r, n in enumerate(lengths.tolist()):
        assert predict[r, :n].tolist() == ref_predict.view(BS, W)[r, :n].tolist()
    assert lengths[3] == 0
    assert (lengths <= torch.tensor(counts, device="cuda")).all()


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_full_packed_window_equals_native_verify(temperature):
    counts = [W] * BS
    native, packed, candidates, starts = _window(counts, 11)
    slots = [1, 2, 3, 4]
    native_backend, packed_backend = _backend(), _backend()
    _prepare(native_backend, slots, temperature, 0)
    _prepare(packed_backend, slots, temperature, 0)
    expected = _verify(native_backend, slots, native, candidates)
    got = _verify(packed_backend, slots, packed, candidates, starts)
    assert got[1].tolist() == expected[1].tolist()
    for r, n in enumerate(expected[1].tolist()):
        assert got[0][r, :n].tolist() == expected[0][r, :n].tolist()


def test_sampled_rows_stop_at_their_computed_rows():
    counts = [2, 1, W, 3]
    native, packed, candidates, starts = _window(counts, 5)
    slots = [1, 2, 3, 4]
    backend = _backend()
    accepted = 0
    for step in range(8):
        _prepare(backend, slots, 1.0, step)
        predict, lengths = _verify(backend, slots, packed, candidates, starts)
        accepted += int((lengths > 1).sum())
        assert (lengths >= 1).all()
        assert (lengths <= torch.tensor(counts, device="cuda")).all()
        for r, n in enumerate(lengths.tolist()):
            # Every emitted token but the last is an accepted draft.
            assert predict[r, : n - 1].tolist() == candidates[r, 1:n].tolist()
    assert accepted > 0


def test_packed_refuses_grammar_masks():
    native, packed, candidates, starts = _window([W] * BS, 0)
    slots = [1, 2, 3, 4]
    backend = _backend()
    _prepare(backend, slots, 0.0, 0)
    info = _info(slots)
    info.vocab_mask = torch.zeros((BS * W, 2), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="packed verification"):
        backend.verify(
            LogitsProcessorOutput(next_token_logits=packed),
            info,
            candidates,
            tree=None,
            query_start_loc=starts,
        )
