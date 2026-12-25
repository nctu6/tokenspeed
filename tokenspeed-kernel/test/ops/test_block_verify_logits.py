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
"""Fused block verification from logits: torch equivalence, law, JIT, offsets."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling.block_verify import block_verify_from_logits
from tokenspeed_kernel.ops.sampling.triton import block_verify_logits as bvl
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def torch_reference(target, draft, cand, temp, u, r, lengths=None):
    """The runtime torch verifier's math with the uniforms passed in."""
    bs, n = cand.shape
    steps = n - 1
    vocab = target.shape[-1]
    t = temp.view(bs, 1, 1).clamp_min(1.0e-6)
    lp = torch.log_softmax(target.view(bs, n, vocab) / t, dim=-1)
    lq = torch.log_softmax(draft[..., :vocab] / t, dim=-1)
    drafts = cand[:, 1:].long()
    ratio = (
        lp[:, :steps].gather(-1, drafts[..., None])[..., 0]
        - lq.gather(-1, drafts[..., None])[..., 0]
    )
    log_p = torch.zeros(bs, device=ratio.device)
    cum = []
    for i in range(steps):
        log_p = torch.clamp(log_p + ratio[:, i], max=0.0)
        cum.append(log_p)
    p = torch.stack(cum, dim=1).exp()
    resid = torch.clamp(
        p[:, : steps - 1, None] * lp[:, 1:steps].exp() - lq[:, 1:].exp(), min=0.0
    ).sum(-1)
    denom = resid + 1.0 - p[:, : steps - 1]
    h = torch.where(denom > 0, resid / denom.clamp_min(1.0e-30), torch.ones_like(resid))
    h = torch.cat([h, p[:, steps - 1 :]], dim=1)
    idx = torch.arange(1, steps + 1, device=h.device)
    live = (
        torch.full((bs,), steps, device=h.device, dtype=torch.long)
        if lengths is None
        else (lengths.long() - 1).clamp(0, steps)
    )
    h = torch.where(idx[None, :] == live[:, None], p, h)
    ok = (u.clamp_min(1.0e-7) <= h) & (idx[None, :] <= live[:, None])
    acc = torch.where(ok, idx, torch.zeros_like(idx)).amax(dim=1)
    rows = torch.arange(bs, device=h.device)
    pa = torch.where(
        acc > 0,
        p.gather(1, (acc - 1).clamp_min(0)[:, None])[:, 0],
        torch.ones_like(acc, dtype=p.dtype),
    )
    p_row = lp[rows, acc].exp()
    q_row = lq[rows, acc.clamp_max(steps - 1)].exp()
    res = torch.clamp(pa[:, None] * p_row - q_row, min=0.0)
    res = torch.where(
        (acc == live)[:, None] | (res.sum(-1, keepdim=True) <= 0), p_row, res
    )
    g = -torch.log(-torch.log(r.clamp(1.0e-7, 1.0 - 1.0e-7)))
    final = (torch.log(res.clamp_min(1.0e-38)) + g).argmax(-1)
    pos = torch.arange(n, device=h.device)[None, :]
    toks = torch.cat([drafts, drafts[:, :1]], dim=1)
    out = torch.where(pos < acc[:, None], toks, torch.zeros_like(toks))
    out = torch.where(pos == acc[:, None], final[:, None], out)
    index = torch.where(pos <= acc[:, None], rows[:, None] * n + pos, -1)
    return out.to(torch.int32), index.to(torch.int32), acc.to(torch.int32)


def make_case(bs, steps, vocab, seed, draft_cols=None, peaked=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = steps + 1
    scale = 3.0 if peaked else 1.0
    target = torch.randn(bs * n, vocab, device="cuda", generator=g) * scale
    draft = torch.randn(bs, steps, draft_cols or vocab, device="cuda", generator=g)
    draft = draft * scale
    # Candidates are sampled from the draft law so accepts are common.
    q = torch.softmax(draft[..., :vocab], -1)
    drafts = torch.multinomial(q.view(-1, vocab), 1, generator=g).view(bs, steps)
    anchor = torch.randint(0, vocab, (bs, 1), device="cuda", generator=g)
    cand = torch.cat([anchor, drafts], 1).to(torch.int32)
    temp = 0.3 + 1.2 * torch.rand(bs, device="cuda", generator=g)
    u = torch.rand(bs, steps, device="cuda", generator=g)
    r = torch.rand(bs, vocab, device="cuda", generator=g)
    return target, draft, cand, temp, u, r


def run_fused(target, draft, cand, temp, u, r, lengths=None, index_base=0):
    bs, n = cand.shape
    predict = torch.full((bs * n,), -7, dtype=torch.int32, device="cuda")
    index = torch.full((bs, n), -7, dtype=torch.int32, device="cuda")
    length = torch.full((bs,), -7, dtype=torch.int32, device="cuda")
    block_verify_from_logits(
        predict=predict,
        accept_index=index,
        accept_length=length,
        target_logits=target,
        draft_logits=draft,
        candidates=cand,
        temperature=temp,
        coins=u,
        gumbel_uniform=r,
        lengths=lengths,
        index_base=index_base,
    )
    return predict.view(bs, n), index, length


@pytest.mark.parametrize(
    "bs,steps,vocab,draft_cols,peaked",
    [
        (64, 6, 5000, None, False),
        (33, 3, 4097, 4224, False),
        (16, 1, 300, None, True),
        (48, 7, 12000, None, True),
    ],
)
@pytest.mark.parametrize("with_lengths", [False, True])
def test_matches_torch_reference(bs, steps, vocab, draft_cols, peaked, with_lengths):
    """Same uniforms give the same tokens, lengths and indices as the torch law."""
    target, draft, cand, temp, u, r = make_case(
        bs, steps, vocab, seed=bs + steps, draft_cols=draft_cols, peaked=peaked
    )
    lengths = None
    if with_lengths:
        lengths = torch.randint(1, steps + 2, (bs,), device="cuda", dtype=torch.int32)
    want = torch_reference(target, draft, cand, temp, u, r, lengths)
    got = run_fused(target, draft, cand, temp, u, r, lengths)
    mismatched = (got[2] != want[2]).sum().item() + (
        (got[0] != want[0]).any(1).sum().item()
    )
    # fp32 reductions run in a different order; a decision can flip only when a
    # uniform lands within rounding of its threshold.
    assert mismatched <= max(1, bs // 64), mismatched
    same = (got[2] == want[2]) & (got[0] == want[0]).all(1)
    assert torch.equal(got[1][same], want[1][same])
    # Chain layout: zeros after the final token, -1 index after it.
    pos = torch.arange(steps + 1, device="cuda")[None, :]
    assert (got[0][pos > got[2][:, None]] == 0).all()
    assert (got[1][pos > got[2][:, None]] == -1).all()


def test_index_base_offsets_accept_index():
    target, draft, cand, temp, u, r = make_case(8, 4, 1000, seed=1)
    a = run_fused(target, draft, cand, temp, u, r)
    b = run_fused(target, draft, cand, temp, u, r, index_base=24)
    want = torch.where(a[1] >= 0, a[1] + 24 * 5, a[1])
    assert torch.equal(b[1], want)
    assert torch.equal(a[0], b[0])


def test_first_token_follows_the_target_law():
    """Losslessness: the first emitted token is distributed as the target row 0.

    One request repeated ``reps`` times, each copy with its own uniforms and its
    own draft candidates sampled from the draft law.
    """
    vocab, steps, reps = 6, 3, 200_000
    g = torch.Generator(device="cuda").manual_seed(7)
    n = steps + 1
    target_row = torch.randn(n, vocab, device="cuda", generator=g) * 1.5
    draft_row = torch.randn(steps, vocab, device="cuda", generator=g) * 1.5
    target = target_row.repeat(reps, 1)
    draft = draft_row.expand(reps, steps, vocab).contiguous()
    q = torch.softmax(draft_row, -1)
    drafts = torch.multinomial(q, reps, replacement=True, generator=g).T.contiguous()
    cand = torch.cat([torch.zeros(reps, 1, device="cuda", dtype=torch.long), drafts], 1)
    temp = torch.ones(reps, device="cuda")
    u = torch.rand(reps, steps, device="cuda", generator=g)
    r = torch.rand(reps, vocab, device="cuda", generator=g)
    predict, _, length = run_fused(target, draft, cand.to(torch.int32), temp, u, r)
    first = predict[:, 0].long()
    freq = torch.bincount(first, minlength=vocab).double() / reps
    want = torch.softmax(target_row[0].double(), -1)
    # 5 sigma of a binomial proportion at this sample size.
    sigma = (want * (1 - want) / reps).sqrt()
    assert ((freq - want).abs() < 5 * sigma + 1e-4).all(), (freq, want)
    assert length.float().mean() > 0


def test_no_recompile_across_batch_sizes():
    kernels = (
        bvl._block_verify_row_lse,
        bvl._block_verify_residual,
        bvl._block_verify_finish,
    )
    # Warm both integer-specialization classes of the runtime scalars.
    for bs in (16, 17):
        run_fused(*make_case(bs, 4, 2048, seed=bs))
    with assert_no_triton_compile(*kernels):
        for bs in (1, 3, 16, 17, 31, 64, 65):
            run_fused(*make_case(bs, 4, 2048, seed=bs))
            run_fused(*make_case(bs, 4, 2048, seed=bs), index_base=bs)


def test_offsets_past_int32():
    """Rows whose element offset exceeds 2**31 read and write correctly."""
    vocab, steps = 262_144, 1
    n = steps + 1
    bs = (2**31) // (n * vocab) + 64
    need = bs * (n + steps + 1) * vocab * 4 + (1 << 30)
    free, _ = torch.cuda.mem_get_info()
    if free < need:
        pytest.skip("needs about %d GiB free" % (need >> 30))
    target = torch.randn(bs * n, vocab, device="cuda")
    draft = torch.randn(bs, steps, vocab, device="cuda")
    cand = torch.randint(0, vocab, (bs, n), device="cuda", dtype=torch.int32)
    temp = torch.ones(bs, device="cuda")
    u = torch.rand(bs, steps, device="cuda")
    r = torch.rand(bs, vocab, device="cuda")
    got = run_fused(target, draft, cand, temp, u, r)
    # Check the last requests (offsets past 2**31) against the torch law.
    k = 8
    want = torch_reference(
        target[-k * n :], draft[-k:], cand[-k:], temp[-k:], u[-k:], r[-k:]
    )
    assert torch.equal(got[2][-k:], want[2])
    assert torch.equal(got[0][-k:], want[0])
