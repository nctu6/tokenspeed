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
"""Fused block verification from FP32 logits (DSpark draft chains).

The runtime's torch block verifier (``tokenspeed.runtime.sampling.block_verify``)
runs about 25 full-vocabulary passes per request: two ``log_softmax``, gathers,
an ``exp`` of both, a residual sum, the residual law, a Gumbel draw and an
argmax. This module computes the same result with about four passes in three
launches, each request owned by one program (rows split across programs where
the work is per row):

- ``_block_verify_row_lse`` (bs, N + steps): ``logsumexp(logits / T)`` of every
  target row and every draft row (online max/sum over vocabulary blocks).
- ``_block_verify_residual`` (bs, steps - 1): the prefix ratio ``p_i`` of each
  position (recomputed from the gathered token log-probabilities) and its
  residual mass ``R_i = sum_x max(p_i P_{i+1}(x) - Q_{i+1}(x), 0)``.
- ``_block_verify_finish`` (bs): thresholds ``h_i``, the accepted length, the
  residual (or target after a full block) law of the row after it, a Gumbel-max
  draw, and the chain layout of ``predict`` / ``accept_index`` /
  ``accept_length``.

Randomness is an input: ``coins`` (``[bs, steps]``) and ``gumbel_uniform``
(``[bs, V]``) are uniforms the caller draws (the runtime draws them with
``torch.rand`` in the order the torch verifier does), so for a fixed seed the
result is identical to the torch verifier up to fp32 rounding of the reductions.

No atomics and fixed grids. ``N``, ``STEPS``, ``V`` and the block size are fixed
server geometry (compile-time); the batch size, strides and chunk offset are
runtime values. Every global offset that scales with the batch or the vocabulary
is computed in int64.
"""

import torch
from tokenspeed_kernel._triton import libdevice, tl, triton
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_BLOCK = 4096
_NOT_FOUND = 2147483647


@triton.jit
def _scaled(x, t):
    # IEEE division, as torch's ``logits / t``.
    return tl.div_rn(x, t)


@triton.jit(do_not_specialize=["draft_stride"])
def _block_verify_row_lse(
    Target,
    Draft,
    Temperature,
    Lse,
    draft_stride,
    N: tl.constexpr,
    STEPS: tl.constexpr,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1)
    t = tl.maximum(tl.load(Temperature + b), 1.0e-6)
    if r < N:
        base = Target + (b * N + r) * V
    else:
        base = Draft + (b * STEPS + (r - N)) * draft_stride
    m = float("-inf")
    s = 0.0
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(base + offs, offs < V, float("-inf"))
        x = _scaled(x, t)
        m_new = tl.maximum(m, tl.max(x, 0))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        s = s * libdevice.exp(m - m_safe) + tl.sum(libdevice.exp(x - m_safe), 0)
        m = m_new
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    tl.store(Lse + b * (N + STEPS) + r, m_safe + libdevice.log(s))


@triton.jit
def _log_prefix(
    Target,
    Draft,
    Candidates,
    Lse,
    b,
    t,
    upto,
    candidate_stride,
    draft_stride,
    N: tl.constexpr,
    STEPS: tl.constexpr,
    V: tl.constexpr,
):
    """``log p_upto``: clipped running sum of ``log P(x_j) - log Q(x_j)``."""
    log_p = 0.0
    for j in range(0, upto + 1):
        d = tl.load(Candidates + b * candidate_stride + j + 1).to(tl.int64)
        xp = tl.load(Target + (b * N + j) * V + d)
        xq = tl.load(Draft + (b * STEPS + j) * draft_stride + d)
        lp = _scaled(xp, t) - tl.load(Lse + b * (N + STEPS) + j)
        lq = _scaled(xq, t) - tl.load(Lse + b * (N + STEPS) + N + j)
        log_p = tl.minimum(log_p + (lp - lq), 0.0)
    return log_p


@triton.jit(do_not_specialize=["draft_stride", "candidate_stride"])
def _block_verify_residual(
    Target,
    Draft,
    Candidates,
    Temperature,
    Lse,
    Resid,
    draft_stride,
    candidate_stride,
    N: tl.constexpr,
    STEPS: tl.constexpr,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1)
    t = tl.maximum(tl.load(Temperature + b), 1.0e-6)
    log_p = _log_prefix(
        Target, Draft, Candidates, Lse, b, t, i, candidate_stride, draft_stride,
        N, STEPS, V,
    )  # fmt: skip
    p = libdevice.exp(log_p)
    lse_p = tl.load(Lse + b * (N + STEPS) + i + 1)
    lse_q = tl.load(Lse + b * (N + STEPS) + N + i + 1)
    tbase = Target + (b * N + i + 1) * V
    dbase = Draft + (b * STEPS + i + 1) * draft_stride
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < V
        xp = tl.load(tbase + offs, mask, float("-inf"))
        xq = tl.load(dbase + offs, mask, float("-inf"))
        pp = libdevice.exp(_scaled(xp, t) - lse_p)
        qq = libdevice.exp(_scaled(xq, t) - lse_q)
        acc += tl.where(mask, tl.maximum(p * pp - qq, 0.0), 0.0)
    tl.store(Resid + b * (STEPS - 1) + i, tl.sum(acc, 0))


@triton.jit(
    do_not_specialize=[
        "draft_stride",
        "candidate_stride",
        "coin_stride",
        "index_base",
    ]
)
def _block_verify_finish(
    Target,
    Draft,
    Candidates,
    Temperature,
    Lse,
    Resid,
    Coins,
    Gumbel,
    Lengths,
    Predict,
    AcceptIndex,
    AcceptLength,
    draft_stride,
    candidate_stride,
    coin_stride,
    index_base,
    N: tl.constexpr,
    STEPS: tl.constexpr,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
    NP2: tl.constexpr,
    HAS_LENGTHS: tl.constexpr,
    NOT_FOUND: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t = tl.maximum(tl.load(Temperature + b), 1.0e-6)
    if HAS_LENGTHS:
        live = tl.load(Lengths + b).to(tl.int32) - 1
        live = tl.minimum(tl.maximum(live, 0), STEPS)
    else:
        live = STEPS
    # Steps 1-4: prefix ratios, thresholds, longest prefix whose coin passes.
    log_p = 0.0
    acc = 0
    pa = 1.0
    for i in tl.static_range(STEPS):
        d = tl.load(Candidates + b * candidate_stride + i + 1).to(tl.int64)
        xp = tl.load(Target + (b * N + i) * V + d)
        xq = tl.load(Draft + (b * STEPS + i) * draft_stride + d)
        lp = _scaled(xp, t) - tl.load(Lse + b * (N + STEPS) + i)
        lq = _scaled(xq, t) - tl.load(Lse + b * (N + STEPS) + N + i)
        log_p = tl.minimum(log_p + (lp - lq), 0.0)
        p = libdevice.exp(log_p)
        if i < STEPS - 1:
            resid = tl.load(Resid + b * (STEPS - 1) + i)
            denom = resid + 1.0 - p
            h = tl.where(denom > 0, tl.div_rn(resid, tl.maximum(denom, 1.0e-30)), 1.0)
        else:
            h = p
        h = tl.where(i + 1 == live, p, h)
        u = tl.maximum(tl.load(Coins + b * coin_stride + i), 1.0e-7)
        ok = (u <= h) & (i + 1 <= live)
        acc = tl.where(ok, i + 1, acc)
        pa = tl.where(ok, p, pa)
    # Step 5: residual of row ``acc`` (the target law after a full block).
    q_row = tl.minimum(acc, STEPS - 1)
    lse_p = tl.load(Lse + b * (N + STEPS) + acc)
    lse_q = tl.load(Lse + b * (N + STEPS) + N + q_row)
    tbase = Target + (b * N + acc) * V
    dbase = Draft + (b * STEPS + q_row) * draft_stride
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < V
        vp = tl.load(tbase + offs, mask, float("-inf"))
        vq = tl.load(dbase + offs, mask, float("-inf"))
        pp = libdevice.exp(_scaled(vp, t) - lse_p)
        qq = libdevice.exp(_scaled(vq, t) - lse_q)
        total += tl.where(mask, tl.maximum(pa * pp - qq, 0.0), 0.0)
    use_target = (acc == live) | (tl.sum(total, 0) <= 0.0)
    best = tl.full([BLOCK], float("-inf"), dtype=tl.float32)
    best_idx = tl.zeros([BLOCK], dtype=tl.int32)
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < V
        vp = tl.load(tbase + offs, mask, float("-inf"))
        vq = tl.load(dbase + offs, mask, float("-inf"))
        pp = libdevice.exp(_scaled(vp, t) - lse_p)
        qq = libdevice.exp(_scaled(vq, t) - lse_q)
        res = tl.where(use_target, pp, tl.maximum(pa * pp - qq, 0.0))
        r = tl.load(Gumbel + b * V + offs, mask, 0.5)
        r = tl.minimum(tl.maximum(r, 1.0e-7), 1.0 - 1.0e-7)
        g = -libdevice.log(-libdevice.log(r))
        score = libdevice.log(tl.maximum(res, 1.0e-38)) + g
        score = tl.where(mask, score, float("-inf"))
        better = score > best
        best = tl.where(better, score, best)
        best_idx = tl.where(better, offs, best_idx)
    top = tl.max(best, 0)
    final = tl.min(tl.where(best == top, best_idx, NOT_FOUND), 0)
    # Chain layout: accepted drafts, then the final token at ``acc``.
    pos = tl.arange(0, NP2)
    token = tl.load(Candidates + b * candidate_stride + pos + 1, pos < acc, 0)
    out = tl.where(pos == acc, final, tl.where(pos < acc, token, 0))
    tl.store(Predict + b * N + pos, out, pos < N)
    tl.store(
        AcceptIndex + b * N + pos,
        tl.where(pos <= acc, (index_base + b) * N + pos, -1),
        pos < N,
    )
    tl.store(AcceptLength + b, acc)


@register_kernel(
    "sampling",
    "block_verify_logits",
    name="triton_block_verify_logits",
    solution="triton",
    priority=Priority.PORTABLE,
    signatures=format_signatures("target_logits", "dense", {torch.float32}),
)
def triton_block_verify_logits(
    *,
    predict,
    accept_index,
    accept_length,
    target_logits,
    draft_logits,
    candidates,
    temperature,
    coins,
    gumbel_uniform,
    lengths=None,
    index_base=0,
):
    """Fused block verification from logits; see the module docstring.

    Args:
        predict: Int32 ``[bs * n]`` output, chain layout (accepted drafts, then
            the final token, zeros after).
        accept_index: Int32 ``[bs, n]`` output, ``(index_base + b) * n + j`` for
            ``j <= accept_length[b]`` and ``-1`` after.
        accept_length: Int32 ``[bs]`` output, accepted drafts (excludes the final
            token).
        target_logits: FP32 contiguous ``[bs * n, V]``, ``n = steps + 1``.
        draft_logits: FP32 ``[bs, steps, >= V]`` with stride-1 rows; only the
            first ``V`` columns are read.
        candidates: Int32 ``[bs, n]``, anchor then drafts (stride-1 rows).
        temperature: FP32 ``[bs]``, clamped below at 1e-6 like the torch verifier.
        coins: FP32 ``[bs, steps]`` stride-1 prefix uniforms (clamped at 1e-7).
        gumbel_uniform: FP32 contiguous ``[bs, V]`` uniforms of the final draw.
        lengths: Optional ``[bs]`` rows computed per request (packed adaptive
            windows): a request with ``lengths = k + 1`` is verified as a block of
            its first ``k`` drafts.
        index_base: Added to the request index in ``accept_index`` (the first
            request of a chunk).
    """
    bs, n = candidates.shape
    steps = n - 1
    vocab = target_logits.shape[-1]
    if bs == 0:
        return
    if steps < 1:
        raise ValueError("block verification needs at least one draft token")
    if (
        target_logits.dtype != torch.float32
        or draft_logits.dtype != torch.float32
        or not target_logits.is_contiguous()
        or target_logits.shape[0] != bs * n
        or draft_logits.shape[0] != bs
        or draft_logits.shape[1] != steps
        or draft_logits.shape[2] < vocab
        or draft_logits.stride(2) != 1
        or draft_logits.stride(1) != draft_logits.stride(0) // steps
        or candidates.stride(1) != 1
        or coins.shape != (bs, steps)
        or coins.stride(1) != 1
        or gumbel_uniform.shape != (bs, vocab)
        or not gumbel_uniform.is_contiguous()
    ):
        raise ValueError("block_verify_logits: unsupported tensor layout")
    device = target_logits.device
    lse = torch.empty((bs, n + steps), device=device, dtype=torch.float32)
    geometry = dict(N=n, STEPS=steps, V=vocab, BLOCK=_BLOCK)
    _block_verify_row_lse[(bs, n + steps)](
        target_logits,
        draft_logits,
        temperature,
        lse,
        draft_logits.stride(1),
        num_warps=8,
        **geometry,
    )
    resid = lse
    if steps > 1:
        resid = torch.empty((bs, steps - 1), device=device, dtype=torch.float32)
        _block_verify_residual[(bs, steps - 1)](
            target_logits,
            draft_logits,
            candidates,
            temperature,
            lse,
            resid,
            draft_logits.stride(1),
            candidates.stride(0),
            num_warps=16,
            **geometry,
        )
    _block_verify_finish[(bs,)](
        target_logits,
        draft_logits,
        candidates,
        temperature,
        lse,
        resid,
        coins,
        gumbel_uniform,
        lengths if lengths is not None else candidates,
        predict,
        accept_index,
        accept_length,
        draft_logits.stride(1),
        candidates.stride(0),
        coins.stride(0),
        index_base,
        NP2=triton.next_power_of_2(n),
        HAS_LENGTHS=lengths is not None,
        NOT_FOUND=_NOT_FOUND,
        num_warps=16,
        **geometry,
    )
