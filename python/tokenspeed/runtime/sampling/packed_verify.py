"""Packed verify rows laid out and cut back for the whole-row samplers.

Adaptive DSpark computes only some rows of each request's verify window; the
whole-row samplers (``flashinfer``, ``triton_full``) expand those packed rows
to the native ``[requests * width]`` layout, verify, and cut each request's
chain at its computed rows.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput


def expand_packed_logits(
    logits_output: LogitsProcessorOutput,
    query_start_loc: torch.Tensor,
    width: int,
) -> tuple[LogitsProcessorOutput, torch.Tensor]:
    """Lay packed verify logits out as the native [requests * width] rows.

    Request ``i`` computed the first ``n_i`` rows of its window. Window
    columns at or past ``n_i`` read an arbitrary computed row: they only
    decide positions that ``truncate_packed_verify`` drops. Fixed shapes,
    so the expansion is graph-capturable.
    """
    logits = logits_output.next_token_logits
    if logits is None or logits.ndim != 2 or logits.shape[0] == 0:
        raise ValueError("packed verification needs whole logit rows")
    bs = query_start_loc.shape[0] - 1
    starts = query_start_loc[:-1].to(torch.int64)
    lengths = query_start_loc.diff().to(torch.int32)
    columns = torch.arange(width, device=logits.device)
    rows = (starts[:, None] + columns[None, :]).clamp_(0, logits.shape[0] - 1)
    rows = torch.where(columns[None, :] < lengths[:, None], rows, 0)
    expanded = logits.index_select(0, rows.view(bs * width))
    return replace(logits_output, next_token_logits=expanded), lengths


def truncate_packed_verify(
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    accept_length: torch.Tensor,
    lengths: torch.Tensor,
) -> None:
    """Stop each request's chain at its computed rows.

    The token emitted at window position ``j`` is a sample of row ``j``'s
    target distribution (an accepted draft, or the residual draw after a
    rejection), so cutting the chain after ``n_i`` positions emits what a
    native verify of an ``n_i - 1``-token draft emits: in distribution, and
    exactly for greedy rows. Acceptance never runs past the last computed
    input row, so no KV row outside the packed rows is committed.
    """
    bs, width = accept_index.shape
    columns = torch.arange(width, device=accept_index.device)[None, :]
    accept_length.copy_(torch.minimum(accept_length, lengths))
    accept_index.masked_fill_(columns >= accept_length[:, None], -1)
    # The OOV guard audits the whole output window; keep unused IDs valid.
    predict.view(bs, width).masked_fill_(columns >= lengths[:, None], 0)
