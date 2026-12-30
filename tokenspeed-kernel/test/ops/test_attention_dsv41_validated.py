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
"""The dsv41 launchers validate a signature once; a bad signature still fails every time."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41 import _validated
from tokenspeed_kernel.ops.attention.dsv41 import triton as impl

# Row width of the SWA formats; the cache holds 6 pages of 64 rows.
FORMAT = "swa_v4"
ROW = impl._LAYOUTS[FORMAT][3]


def test_plan_cache_empties_at_its_limit(monkeypatch):
    monkeypatch.setattr(_validated, "_PLAN_LIMIT", 3)
    cache = _validated.PlanCache()
    for key in range(3):
        cache.store(key, key)
    assert len(cache.plans) == 3
    cache.store(3, 3)
    assert cache.plans == {3: 3}


def test_tensor_signature_follows_dtype_shape_and_strides():
    base = torch.zeros(4, 6)
    same = torch.ones(4, 6)
    assert _validated.tensor_signature(base) == _validated.tensor_signature(same)
    assert _validated.tensor_signature(None) is None
    for other in (
        torch.zeros(4, 6, dtype=torch.float64),
        torch.zeros(6, 4),
        torch.zeros(6, 4).t(),
        torch.zeros(4, 12)[:, ::2],
    ):
        assert _validated.tensor_signature(base) != _validated.tensor_signature(other)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
class TestGpuLaunchers:
    @staticmethod
    def _swa_inputs(tokens):
        torch.manual_seed(tokens)
        values = torch.randn(tokens, 512, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(tokens, device="cuda", dtype=torch.int32)
        rope = torch.randn(4096, 64, device="cuda", dtype=torch.float32)
        slots = torch.arange(64, 64 + tokens, device="cuda", dtype=torch.int32)
        storage = torch.zeros((6, 64 * ROW), device="cuda", dtype=torch.uint8)
        weight = torch.randn(512, device="cuda", dtype=torch.bfloat16)
        return values, positions, rope, storage.view(6, 64, ROW), slots, weight

    def test_swa_scatter_repeats_bit_exact_and_rejects_bad_signatures(self):
        values, positions, rope, cache, slots, weight = self._swa_inputs(64)
        first = torch.empty_like(values)
        dsv41.swa_rope_scatter(
            values, positions, rope, cache, slots, FORMAT, first, weight, 1e-6
        )
        for _ in range(2):
            again = torch.empty_like(values)
            dsv41.swa_rope_scatter(
                values, positions, rope, cache, slots, FORMAT, again, weight, 1e-6
            )
            torch.testing.assert_close(again, first, rtol=0, atol=0)
        # Same op, signatures the cached one does not cover: each is refused,
        # on every call.
        for _ in range(2):
            with pytest.raises(ValueError, match="positions"):
                dsv41.swa_rope_scatter(
                    values, positions[:-1], rope, cache, slots, FORMAT, first,
                    weight, 1e-6,
                )  # fmt: skip
            with pytest.raises(ValueError, match="BF16"):
                dsv41.swa_rope_scatter(
                    values[:, :256], positions, rope, cache, slots, FORMAT, None,
                    weight, 1e-6,
                )  # fmt: skip
            with pytest.raises(ValueError, match="positive epsilon"):
                dsv41.swa_rope_scatter(
                    values, positions, rope, cache, slots, FORMAT, first, weight, 0.0
                )

    def test_cache_gather_and_scatter_follow_the_signature(self):
        values, _, _, cache, slots, _ = self._swa_inputs(64)
        dsv41.cache_scatter(values, cache, slots, FORMAT)
        want = dsv41.cache_gather(cache, slots, FORMAT, None)
        for _ in range(2):
            torch.testing.assert_close(
                dsv41.cache_gather(cache, slots, FORMAT, None), want, rtol=0, atol=0
            )
        out = torch.empty_like(want)
        assert dsv41.cache_gather(cache, slots, FORMAT, out) is out
        # A different slot count is a different signature with its own output.
        assert dsv41.cache_gather(cache, slots[:8], FORMAT, None).shape == (8, 512)
        for _ in range(2):
            with pytest.raises(ValueError, match="out must"):
                dsv41.cache_gather(cache, slots[:8], FORMAT, out)
            with pytest.raises(ValueError, match="int32/int64"):
                dsv41.cache_gather(cache, slots.float(), FORMAT, None)
            with pytest.raises(ValueError, match="rows must be"):
                dsv41.cache_scatter(values[:, :256], cache, slots, FORMAT)

    def test_gather_and_scatter_can_write_workspace_rows_directly(self):
        # The prefill break writes the old SWA prefix and the step rows straight
        # into their rows of the KV workspace instead of staging and copying.
        values, positions, rope, cache, slots, weight = self._swa_inputs(48)
        old = torch.arange(64 + 200, 64 + 200 + 20, device="cuda", dtype=torch.int32)
        dsv41.cache_scatter(
            torch.randn(20, 512, device="cuda", dtype=torch.bfloat16),
            cache,
            old,
            FORMAT,
        )
        prefix_rows, first = 20, 7
        staged = torch.full((100, 512), 3.0, device="cuda", dtype=torch.bfloat16)
        direct = staged.clone()
        prefixes = dsv41.cache_gather(cache, old, FORMAT, None)
        current = torch.empty_like(values)
        dsv41.swa_rope_scatter(
            values, positions, rope, cache.clone(), slots, FORMAT, current, weight, 1e-6
        )
        staged[first : first + prefix_rows].copy_(prefixes)
        staged[first + prefix_rows : first + prefix_rows + 48].copy_(current)
        dsv41.cache_gather(
            cache, old, FORMAT, direct[first : first + prefix_rows]
        )
        dsv41.swa_rope_scatter(
            values,
            positions,
            rope,
            cache.clone(),
            slots,
            FORMAT,
            direct[first + prefix_rows : first + prefix_rows + 48],
            weight,
            1e-6,
        )
        torch.testing.assert_close(direct, staged, rtol=0, atol=0)
