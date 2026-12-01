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

"""Packed verify rows that keep the sequence mixers on the native layout.

An adaptive verify forward computes only some of each request's verify
window: request ``i`` keeps its first ``n_i`` rows. Token-wise layers
(projections, MLPs, norms, the LM head) run on the packed rows alone, which
is where the savings are. Sequence mixers (attention, linear attention)
run on the native fixed-width layout instead, so every backend and its
graph metadata stay as they are: the mixer expands its packed inputs to the
native rows and gathers its output back. A dropped row repeats its
request's last computed row; its output, and the cache and state it
writes past that row, are never accepted: verify accepts at most ``n_i``
rows of request ``i``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class PackedDecodeRows:
    """The rows a packed decode forward computes.

    Attributes:
        rows: ``[packed]`` int64 native row (``request * width + column``)
            of each packed row, in request then column order.
        fill: ``[native]`` int64 packed row each native row reads: itself
            when computed, else its request's last computed row.
        native_tokens: Rows of the native layout (``requests * width``).
    """

    rows: torch.Tensor
    fill: torch.Tensor
    native_tokens: int
    # Positions are the same tensor in every layer: expanded once.
    _positions: tuple[torch.Tensor, torch.Tensor] | None = field(
        default=None, repr=False
    )

    def expand(self, *packed: torch.Tensor) -> list[torch.Tensor]:
        """Each tensor on the native rows (dim 0), one gather for views that
        are adjacent column slices of one row-major projection."""
        base = _common_base(packed)
        if base is None:
            return [t.index_select(0, self.fill) for t in packed]
        native = base.index_select(0, self.fill)
        return list(native.split([t.shape[1] for t in packed], dim=1))

    def expand_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """``positions`` (``[tokens]`` or ``[3, tokens]``) on the native rows."""
        cached = self._positions
        if cached is not None and cached[0] is positions:
            return cached[1]
        native = positions.index_select(positions.ndim - 1, self.fill)
        self._positions = (positions, native)
        return native

    def gather(self, native: torch.Tensor) -> torch.Tensor:
        """The packed rows of a native-layout ``native`` (rows on dim 0)."""
        return native.index_select(0, self.rows)


def _common_base(views: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
    """The ``[rows, sum(widths)]`` tensor the 2D ``views`` slice side by side,
    or None when they are not adjacent column slices of one storage."""
    first = views[0]
    if any(
        v.ndim != 2
        or v.stride(1) != 1
        or v.stride(0) != first.stride(0)
        or v.shape[0] != first.shape[0]
        or v.dtype != first.dtype
        or v.untyped_storage().data_ptr() != first.untyped_storage().data_ptr()
        for v in views
    ):
        return None
    offset = first.storage_offset()
    for v in views:
        if v.storage_offset() != offset:
            return None
        offset += v.shape[1]
    width = offset - first.storage_offset()
    if width > first.stride(0):
        return None
    return first.as_strided((first.shape[0], width), (first.stride(0), 1))


__all__ = ["PackedDecodeRows"]
