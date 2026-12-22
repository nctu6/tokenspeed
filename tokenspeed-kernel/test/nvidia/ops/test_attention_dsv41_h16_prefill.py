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
"""SM90 16-head sparse MLA prefill (DeepGEMM) against a float32 reference."""

import os
import subprocess
import sys

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from utils import assert_no_cute_compile  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_hopper
    or not dsv41.is_h16_prefill_available(),
    reason="requires SM90 and the DeepGEMM sm90_sparse_mla_prefill_h16 kernel",
)

SCALE = 512**-0.5
SWA = 128
# Output is BF16 and P is rounded to BF16: the observed error is 0.2-0.4 % of the
# largest reference value; 1 % catches any indexing, scaling or masking bug.
REL_TOL = 0.01


def _reference(q, kv, indices, sink):
    tokens, heads, _ = q.shape
    out = torch.zeros(tokens, heads, 512, dtype=torch.float32, device=q.device)
    kvf = kv.reshape(-1, 512).float()
    for t in range(tokens):
        idx = indices[t].long()
        idx = idx[idx >= 0]
        if idx.numel() == 0:
            continue
        rows = kvf[idx]
        scores = (q[t].float() @ rows.T) * SCALE
        if sink is not None:
            scores = torch.cat([scores, sink[:, None]], 1)
        probs = torch.softmax(scores, dim=1)
        out[t] = probs[:, : rows.shape[0]] @ rows
    return out


def _indices(tokens, kind, hist, topk, seed, device="cuda"):
    """Workspace [history rows | SWA keys]: a token's list is its sliding window of
    SWA keys, then its selected history rows (-1 padded)."""
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(hist, generator=gen)
    idx = torch.full((tokens, SWA + topk), -1, dtype=torch.int32)
    for t in range(tokens):
        win = torch.arange(max(0, t - SWA + 1), t + 1) + hist
        idx[t, : win.numel()] = win.to(torch.int32)
        if kind == "causal":  # every visible history row: lists are nested prefixes
            sel = torch.arange(hist * (t + 1) // tokens)[:topk]
        elif kind == "shared":  # one selection for every token
            sel = perm[: min(topk, hist)]
        elif kind == "drift":  # the selection slides: neighbours share most rows
            off = (t * 32) % max(hist, 1)
            sel = torch.cat([perm, perm])[off : off + min(topk, hist)]
        elif kind == "random":  # independent selection per token
            sel = torch.randperm(hist, generator=gen)[: min(topk, hist)]
        else:
            raise ValueError(kind)
        idx[t, SWA : SWA + sel.numel()] = sel.to(torch.int32)
    return idx.to(device)


def _inputs(tokens, kind="causal", hist=300, topk=512, seed=0, sink=True):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    indices = _indices(tokens, kind, hist, topk, seed)
    q = (torch.randn(tokens, 16, 512, generator=gen, device="cuda") * 2.5).bfloat16()
    kv = (
        torch.randn(hist + tokens, 1, 512, generator=gen, device="cuda") * 0.6
    ).bfloat16()
    s = torch.randn(16, generator=gen, device="cuda") * 0.5 if sink else None
    return q, kv, indices, s


def _check(tokens, **kwargs):
    q, kv, indices, sink = _inputs(tokens, **kwargs)
    out = dsv41.selected_prefill_h16(q, kv, indices, sink, SCALE)
    ref = _reference(q, kv, indices, sink)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert torch.isfinite(out.float()).all()
    err = (out.float() - ref).abs().amax()
    assert err <= REL_TOL * ref.abs().amax().clamp_min(1e-3), (
        tokens,
        kwargs,
        float(err),
    )


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 33, 130, 300])
def test_matches_float32_reference(tokens):
    _check(tokens, kind="causal", seed=tokens)


@pytest.mark.parametrize("kind", ["causal", "shared", "drift", "random"])
@pytest.mark.parametrize("sink", [True, False])
def test_selection_overlap_patterns(kind, sink):
    _check(130, kind=kind, hist=900, seed=3, sink=sink)


def test_swa_only_and_short_history():
    _check(70, kind="causal", hist=0, topk=0, seed=5)
    _check(70, kind="shared", hist=20, topk=512, seed=6)


def test_varying_list_lengths_and_empty_lists():
    tokens = 77
    q, kv, indices, sink = _inputs(tokens, kind="random", hist=900, seed=9)
    lengths = torch.tensor([0, 1, 5, 64, 200, 640, 130], device="cuda")
    keep = (
        torch.arange(indices.shape[1], device="cuda")[None, :]
        < lengths[torch.arange(tokens, device="cuda") % 7][:, None]
    )
    indices = indices.masked_fill(~keep, -1)
    # Holes inside a list, not only a ragged tail.
    indices[10, 3:40:3] = -1
    out = dsv41.selected_prefill_h16(q, kv, indices, sink, SCALE)
    ref = _reference(q, kv, indices, sink)
    assert torch.isfinite(out.float()).all()
    assert (out.float() - ref).abs().amax() <= REL_TOL * ref.abs().amax()
    # No valid index: the sink adds no value, the output is zero.
    assert not out[0].any() and not out[7].any()
    out = dsv41.selected_prefill_h16(q, kv, indices, None, SCALE)
    ref = _reference(q, kv, indices, None)
    assert (out.float() - ref).abs().amax() <= REL_TOL * ref.abs().amax()
    assert not out[0].any()


def test_output_is_repeatable_and_row_stable():
    q, kv, indices, sink = _inputs(257, kind="drift", hist=900, seed=11)
    first = dsv41.selected_prefill_h16(q, kv, indices, sink, SCALE)
    again = dsv41.selected_prefill_h16(q, kv, indices, sink, SCALE)
    torch.testing.assert_close(first, again, rtol=0, atol=0)
    # A different row count only changes which tokens share a group.
    part = dsv41.selected_prefill_h16(q[:130], kv, indices[:130], sink, SCALE)
    ref = first[:130].float()
    assert (part.float() - ref).abs().amax() <= 0.01 * ref.abs().amax()


def test_strided_padded_query_view_and_explicit_out():
    q, kv, indices, sink = _inputs(40, kind="shared", hist=600, seed=13)
    padded = torch.zeros(40, 64, 512, dtype=torch.bfloat16, device="cuda")
    padded[:, :16] = q
    sink64 = torch.cat([sink, torch.full((48,), -float("inf"), device="cuda")])
    ref = dsv41.selected_prefill_h16(q, kv, indices, sink, SCALE)
    out = torch.empty_like(q)
    got = dsv41.selected_prefill_h16(padded[:, :16], kv, indices, sink64, SCALE, out)
    assert got is out
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_int64_indices_and_workspace_without_unit_axis():
    q, kv, indices, sink = _inputs(40, kind="shared", hist=600, seed=14)
    ref = dsv41.selected_prefill_h16(q, kv, indices, sink, SCALE)
    out = dsv41.selected_prefill_h16(q, kv[:, 0], indices.long(), sink, SCALE)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_workspace_rows_beyond_int32_bytes():
    # Row bases past 2**31 bytes of the workspace: byte offsets overflow int32.
    q, kv, indices, sink = _inputs(36, kind="drift", hist=300, seed=15)
    first = 2**31 // (512 * 2) + 5
    big = torch.zeros(
        (first + kv.shape[0], 1, 512), dtype=torch.bfloat16, device="cuda"
    )
    big[first:] = kv
    assert first * 512 * 2 > 2**31
    near = dsv41.selected_prefill_h16(q, kv, indices, sink, SCALE)
    far = dsv41.selected_prefill_h16(
        q, big, torch.where(indices >= 0, indices + first, indices), sink, SCALE
    )
    torch.testing.assert_close(far, near, rtol=0, atol=0)
    del big


def _stray_index_run():
    # Child process: hand the kernel one index at or past the row count of the workspace it gets.
    q, kv, indices, sink = _inputs(40, kind="drift", hist=300, seed=21)
    rows = kv.shape[0]
    if sys.argv[2] == "view":
        # Valid in the parent allocation, but past the view that is passed.
        dsv41.selected_prefill_h16(q, kv[: rows - 1], indices, sink, SCALE)
    else:
        indices[9, SWA + 1] = int(sys.argv[2])
        dsv41.selected_prefill_h16(q, kv, indices, sink, SCALE)
    torch.cuda.synchronize()


@pytest.mark.parametrize("stray", ["340", "347", str(2**31 - 1), "view"])
def test_index_past_the_workspace_traps_with_a_message(stray):
    # A stray KV row id must fail explicitly: no clamping, no dropped row, no read outside the
    # allocation (which faults the GPU with Xid 31). The child's CUDA context dies with the trap.
    # The workspace has 300 history rows + 40 tokens = 340 rows.
    done = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "stray_index", stray],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode != 0
    output = done.stdout + done.stderr
    assert "sm90_sparse_mla_prefill_h16: KV row id" in output, output
    bound = 339 if stray == "view" else 340
    assert f"out of range [0, {bound})" in output, output


def _jit_entries():
    root = (os.environ.get("JIT_CACHE_DIR") or os.path.expanduser("~/.dj")).split(":")[
        0
    ]
    if not os.path.isdir(root):
        return set()
    return {
        os.path.join(d, e)
        for d, dirs, _ in os.walk(root)
        for e in dirs
        if "sparse_mla_prefill" in os.path.join(d, e)
    }


def test_no_compile_across_row_counts():
    sizes = [1, 3, 8, 64, 130, 257, 1000]
    q, kv, indices, sink = _inputs(max(sizes), kind="drift", hist=400, seed=17)
    dsv41.selected_prefill_h16(q[:1], kv, indices[:1], sink, SCALE)
    before = _jit_entries()
    with assert_no_cute_compile():
        for rows in sizes:
            dsv41.selected_prefill_h16(q[:rows], kv, indices[:rows], sink, SCALE)
        # The capacity may differ too (SWA-only layers have 128 slots).
        dsv41.selected_prefill_h16(q[:50], kv, indices[:50, :SWA], sink, SCALE)
        # The row count is a runtime argument: workspaces of other sizes reuse the binary.
        for rows in (kv.shape[0] - 1, kv.shape[0] - 37, kv.shape[0]):
            dsv41.selected_prefill_h16(
                q[:30], kv[:rows], indices[:30].clamp_max(rows - 1), sink, SCALE
            )
    torch.cuda.synchronize()
    assert _jit_entries() == before


def test_rejects_wrong_contract():
    q, kv, indices, sink = _inputs(8, kind="shared", hist=100, seed=19)
    with pytest.raises(ValueError):
        dsv41.selected_prefill_h16(torch.cat([q, q], dim=1), kv, indices, sink, SCALE)
    with pytest.raises(ValueError):
        dsv41.selected_prefill_h16(q, kv[..., :256], indices, sink, SCALE)
    with pytest.raises(ValueError):
        dsv41.selected_prefill_h16(q, kv, indices[:4], sink, SCALE)
    with pytest.raises(ValueError):
        wide = torch.full((8, 1025), -1, dtype=torch.int32, device="cuda")
        dsv41.selected_prefill_h16(q, kv, wide, sink, SCALE)
    with pytest.raises(ValueError):
        dsv41.selected_prefill_h16(q, kv, indices, sink[:8], SCALE)


if __name__ == "__main__":
    {"stray_index": _stray_index_run}[sys.argv[1]]()
