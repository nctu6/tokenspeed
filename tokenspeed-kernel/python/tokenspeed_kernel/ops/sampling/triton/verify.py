# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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

# TokenSpeed samples target rows first, then verifies by token-id comparison.

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import pdl_enabled


@triton.jit(
    do_not_specialize=[
        "predicts_stride",
        "accept_index_row_stride",
        "accept_index_col_stride",
        "accept_token_num_stride",
        "candidates_row_stride",
        "candidates_col_stride",
        "target_sampled_stride",
        "row_accept_stride",
    ],
)
def _verify_chain_target_sampled_kernel(
    predicts_ptr,
    accept_index_ptr,
    accept_token_num_ptr,
    candidates_ptr,
    target_sampled_ptr,
    row_accept_ptr,
    predicts_stride,
    accept_index_row_stride,
    accept_index_col_stride,
    accept_token_num_stride,
    candidates_row_stride,
    candidates_col_stride,
    target_sampled_stride,
    row_accept_stride,
    NUM_DRAFT_TOKENS: tl.constexpr,
    WRITE_REJECTED_TARGETS: tl.constexpr,
    FROM_ROW_DECISIONS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    row = tl.program_id(0).to(tl.int64)
    base = row * NUM_DRAFT_TOKENS

    tl.store(accept_index_ptr + row * accept_index_row_stride, base)

    active = tl.full((), 1, tl.int32)
    num_accepted = tl.full((), 0, tl.int32)
    for i in tl.range(1, NUM_DRAFT_TOKENS):
        target_id = tl.load(target_sampled_ptr + (base + i - 1) * target_sampled_stride)
        if WRITE_REJECTED_TARGETS:
            # The Torch greedy reference converts target ids before comparing.
            target_id = target_id.to(tl.int32)
        draft_id = tl.load(
            candidates_ptr + row * candidates_row_stride + i * candidates_col_stride
        )
        if FROM_ROW_DECISIONS:
            # The row decided acceptance itself; an accepted row emits its
            # draft, a rejected one the token it would stop on.
            accepted = tl.load(row_accept_ptr + (base + i - 1) * row_accept_stride) != 0
            match = (active != 0) & accepted
            target_id = tl.where(accepted, draft_id, target_id)
        else:
            match = (active != 0) & (draft_id == target_id)

        if WRITE_REJECTED_TARGETS:
            tl.store(predicts_ptr + (base + i - 1) * predicts_stride, target_id)
            tl.store(
                accept_index_ptr
                + row * accept_index_row_stride
                + i * accept_index_col_stride,
                tl.where(match, base + i, -1),
            )
        else:
            tl.store(
                predicts_ptr + (base + i - 1) * predicts_stride, target_id, mask=match
            )
            tl.store(
                accept_index_ptr
                + row * accept_index_row_stride
                + i * accept_index_col_stride,
                base + i,
                mask=match,
            )

        num_accepted = tl.where(match, i, num_accepted)
        active = tl.where(match, 1, 0)

    if WRITE_REJECTED_TARGETS:
        last = base + NUM_DRAFT_TOKENS - 1
        tl.store(
            predicts_ptr + last * predicts_stride,
            tl.load(target_sampled_ptr + last * target_sampled_stride),
        )
    final_id = tl.load(
        target_sampled_ptr + (base + num_accepted) * target_sampled_stride
    )
    tl.store(accept_token_num_ptr + row * accept_token_num_stride, num_accepted)
    tl.store(predicts_ptr + (base + num_accepted) * predicts_stride, final_id)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _check_chain_inputs(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    target_sampled: torch.Tensor,
) -> None:
    if candidates.ndim != 2:
        raise ValueError(f"candidates must be 2D, got {candidates.ndim}D")
    if accept_index.shape != candidates.shape:
        raise ValueError(
            f"accept_index shape {accept_index.shape} must match candidates {candidates.shape}"
        )
    bs, num_draft_tokens = candidates.shape
    if num_draft_tokens < 1:
        raise ValueError("A verification chain must contain its anchor token")
    total = bs * num_draft_tokens
    if predicts.ndim != 1 or accept_token_num.ndim != 1:
        raise ValueError(
            "Verification token and length outputs must be one-dimensional"
        )
    if predicts.shape[0] < total:
        raise ValueError(f"predicts is too small: {predicts.shape[0]} < {total}")
    if accept_token_num.shape[0] < bs:
        raise ValueError(
            f"accept_token_num is too small: {accept_token_num.shape[0]} < {bs}"
        )
    if target_sampled.numel() < total:
        raise ValueError(
            f"target_sampled is too small: {target_sampled.numel()} < {total}"
        )
    if candidates.dtype != torch.int32:
        raise ValueError(f"candidates must be int32, got {candidates.dtype}")
    if predicts.dtype != torch.int32:
        raise ValueError(f"predicts must be int32, got {predicts.dtype}")
    if accept_index.dtype != torch.int32:
        raise ValueError(f"accept_index must be int32, got {accept_index.dtype}")
    if accept_token_num.dtype != torch.int32:
        raise ValueError(
            f"accept_token_num must be int32, got {accept_token_num.dtype}"
        )
    if target_sampled.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"target_sampled must be int32 or int64, got {target_sampled.dtype}"
        )
    if candidates.device.type != "cuda":
        raise ValueError("verify_chain_target_sampled requires CUDA tensors")
    if any(
        t.device != candidates.device
        for t in (predicts, accept_index, accept_token_num, target_sampled)
    ):
        raise ValueError("Verification inputs and outputs must share a device")


def verify_chain_target_sampled(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    target_sampled: torch.Tensor,
    *,
    write_rejected_targets: bool,
    enable_pdl: bool | None = None,
) -> None:
    """Verify a chain against target token ids, with an explicit output policy.

    Args:
        predicts: Writable int32 [>= batch * width] target-token destination.
        accept_index: Writable int32 [batch,width] flattened accepted row ids.
        accept_token_num: Writable int32 [>= batch] accepted draft counts,
            excluding the bonus token (callers add one).
        candidates: Int32 [batch,width] draft chain; column zero is its anchor.
        target_sampled: Int32/int64 target ids with at least batch * width entries.
        write_rejected_targets: True writes every target id as int32, compares
            after the same int32 conversion, and fills rejected indices with -1,
            matching the Torch greedy reference. False preserves rejected token
            and index tails, so accept_index must be -1-filled on entry.
        enable_pdl: Override the platform PDL setting when supplied.

    Returns:
        None. Supplied outputs are updated in place; each chain emits its
        longest matching draft prefix and the target's following bonus token.
    """
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    _check_chain_inputs(
        predicts, accept_index, accept_token_num, candidates, target_sampled
    )
    bs, num_draft_tokens = candidates.shape
    if bs == 0:
        return

    target_sampled = target_sampled.reshape(-1)
    extra_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _verify_chain_target_sampled_kernel[(bs,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        target_sampled,
        None,
        predicts.stride(0),
        *accept_index.stride(),
        accept_token_num.stride(0),
        *candidates.stride(),
        target_sampled.stride(0),
        0,
        NUM_DRAFT_TOKENS=num_draft_tokens,
        WRITE_REJECTED_TARGETS=write_rejected_targets,
        FROM_ROW_DECISIONS=False,
        ENABLE_PDL=enable_pdl,
        num_warps=1,
        **extra_kwargs,
    )


def verify_chain_row_decisions(
    *,
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    row_accept: torch.Tensor,
    row_token: torch.Tensor,
) -> None:
    """Walk a chain whose rows already decided acceptance.

    Row ``r`` of request ``b`` (flat row ``b * N + r``) accepted draft
    ``candidates[b, r + 1]`` when ``row_accept`` is nonzero, and emits
    ``row_token`` when the chain stops there. Outputs follow
    ``verify_chain_target_sampled(write_rejected_targets=False)``: each chain
    emits its accepted draft prefix, then the token of the first rejecting row
    (or of the last row); rejected index and token tails are left as they
    were, so ``accept_index`` must be -1-filled on entry.

    Args:
        predicts: Writable int32 ``[>= bs * N]`` emitted-token destination.
        accept_index: Writable int32 ``[bs, N]`` flattened accepted row ids.
        accept_token_num: Writable int32 ``[>= bs]`` accepted draft counts,
            excluding the bonus token (callers add one).
        candidates: Int32 ``[bs, N]`` draft chain; column zero is its anchor.
        row_accept: Int32 ``[>= bs * N]`` per-row accept decisions.
        row_token: Int32 ``[>= bs * N]`` per-row stop tokens.

    Returns:
        None. Supplied outputs are updated in place.
    """
    if row_accept.ndim != 1 or row_token.ndim != 1:
        raise ValueError("row_accept and row_token must be one-dimensional")
    if row_accept.dtype != torch.int32 or row_token.dtype != torch.int32:
        raise ValueError(
            f"row_accept and row_token must be int32, got {row_accept.dtype} and "
            f"{row_token.dtype}"
        )
    total = candidates.numel()
    if row_accept.shape[0] < total:
        raise ValueError(f"row_accept is too small: {row_accept.shape[0]} < {total}")
    if row_accept.device != candidates.device:
        raise ValueError("Verification inputs and outputs must share a device")
    _check_chain_inputs(predicts, accept_index, accept_token_num, candidates, row_token)
    bs, num_draft_tokens = candidates.shape
    if bs == 0:
        return

    enable_pdl = pdl_enabled()
    extra_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _verify_chain_target_sampled_kernel[(bs,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        row_token,
        row_accept,
        predicts.stride(0),
        *accept_index.stride(),
        accept_token_num.stride(0),
        *candidates.stride(),
        row_token.stride(0),
        row_accept.stride(0),
        NUM_DRAFT_TOKENS=num_draft_tokens,
        WRITE_REJECTED_TARGETS=False,
        FROM_ROW_DECISIONS=True,
        ENABLE_PDL=enable_pdl,
        num_warps=1,
        **extra_kwargs,
    )


@triton.jit
def _merge_exact_verify_kernel(
    predict_ptr,
    index_ptr,
    length_ptr,
    exact_predict_ptr,
    exact_index_ptr,
    exact_length_ptr,
    slots_ptr,
    valid_ptr,
    temperature_ptr,
    top_k_ptr,
    top_p_ptr,
    min_p_ptr,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    SAMPLING_EPS: tl.constexpr,
    TOP_K_DISABLED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    exact = (
        (tl.load(valid_ptr + slot) == 0)
        | (tl.load(temperature_ptr + slot) <= SAMPLING_EPS)
        | (tl.load(top_k_ptr + slot) != TOP_K_DISABLED)
        | (tl.load(top_p_ptr + slot) < 1.0)
        | (tl.load(min_p_ptr + slot) > 0.0)
    )
    column = tl.arange(0, WIDTH_PAD)
    mask = column < WIDTH
    offsets = row * WIDTH + column
    block = tl.load(predict_ptr + offsets, mask)
    chosen = tl.load(exact_predict_ptr + offsets, mask)
    tl.store(predict_ptr + offsets, tl.where(exact, chosen, block), mask)
    block = tl.load(index_ptr + offsets, mask)
    chosen = tl.load(exact_index_ptr + offsets, mask)
    tl.store(index_ptr + offsets, tl.where(exact, chosen, block), mask)
    length = tl.load(length_ptr + row)
    chosen = tl.load(exact_length_ptr + row)
    # The bonus token joins the accepted drafts here.
    tl.store(length_ptr + row, tl.where(exact, chosen, length) + 1)


def merge_exact_verify(
    *,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    accept_length: torch.Tensor,
    exact_predict: torch.Tensor,
    exact_index: torch.Tensor,
    exact_length: torch.Tensor,
    slots: torch.Tensor,
    block_valid: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    min_p_pool: torch.Tensor,
    sampling_eps: float,
    top_k_disabled: int,
) -> None:
    """Merge exact-match verification into block verification, then count the bonus.

    A request keeps its exact-match chain (``exact_*``) when its block-verify
    recorded q is not valid, it is greedy (temperature <= ``sampling_eps``), or
    its target is truncated (top-k, top-p or min-p); every other request keeps
    the block-verified chain. Afterwards ``accept_length`` counts the bonus
    token. One launch replaces the mask arithmetic, three ``torch.where`` copies
    and the increment.

    Args:
        predict: Int32 ``[bs * width]`` block-verified tokens, updated in place.
        accept_index: Int32 ``[bs, width]`` block-verified indices, updated in place.
        accept_length: Int32 ``[>= bs]`` block-verified accepted drafts, updated in place.
        exact_predict: Int32 ``[bs * width]`` exact-match tokens.
        exact_index: Int32 ``[bs, width]`` exact-match indices.
        exact_length: Int32 ``[>= bs]`` exact-match accepted drafts.
        slots: Int32/int64 ``[bs]`` request pool slots.
        block_valid: Bool/uint8/int8/int32 ``[pool]``, nonzero where the slot's
            recorded q belongs to its candidates.
        temperature_pool: FP32 ``[pool]``.
        top_k_pool: Int32 ``[pool]``.
        top_p_pool: FP32 ``[pool]``.
        min_p_pool: FP32 ``[pool]``.
        sampling_eps: Temperatures at or below it are greedy.
        top_k_disabled: The ``top_k_pool`` value that means no top-k.

    Returns:
        None. ``predict``, ``accept_index`` and ``accept_length`` are updated in place.

    Raises:
        ValueError: A tensor has another dtype, layout or device than the kernel reads.
    """
    bs, width = accept_index.shape
    for name, tensor, dtype in (
        ("predict", predict, torch.int32),
        ("accept_index", accept_index, torch.int32),
        ("accept_length", accept_length, torch.int32),
        ("exact_predict", exact_predict, torch.int32),
        ("exact_index", exact_index, torch.int32),
        ("exact_length", exact_length, torch.int32),
        ("temperature_pool", temperature_pool, torch.float32),
        ("top_k_pool", top_k_pool, torch.int32),
        ("top_p_pool", top_p_pool, torch.float32),
        ("min_p_pool", min_p_pool, torch.float32),
    ):
        if tensor.dtype != dtype or not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA {dtype} tensor")
        if tensor.stride(-1) != 1:
            raise ValueError(f"{name} must have contiguous rows")
    if block_valid.dtype not in (torch.bool, torch.uint8, torch.int8, torch.int32):
        raise ValueError("block_valid must be a bool, uint8, int8 or int32 tensor")
    if not block_valid.is_cuda or block_valid.stride(-1) != 1:
        raise ValueError("block_valid must be a contiguous CUDA tensor")
    if slots.dtype not in (torch.int32, torch.int64) or slots.shape != (bs,):
        raise ValueError(f"slots must be an int32/int64 [{bs}] tensor")
    if (
        not accept_index.is_contiguous()
        or not exact_index.is_contiguous()
        or exact_index.shape != (bs, width)
        or predict.shape[0] < bs * width
        or exact_predict.shape[0] < bs * width
        or accept_length.shape[0] < bs
        or exact_length.shape[0] < bs
    ):
        raise ValueError("verification buffers do not cover the batch")
    if bs == 0:
        return
    _merge_exact_verify_kernel[(bs,)](
        predict,
        accept_index,
        accept_length,
        exact_predict,
        exact_index,
        exact_length,
        slots,
        (
            block_valid.view(torch.uint8)
            if block_valid.dtype == torch.bool
            else block_valid
        ),
        temperature_pool,
        top_k_pool,
        top_p_pool,
        min_p_pool,
        WIDTH=width,
        WIDTH_PAD=triton.next_power_of_2(width),
        SAMPLING_EPS=sampling_eps,
        TOP_K_DISABLED=top_k_disabled,
        num_warps=1,
    )


@triton.jit
def _accepted_counts_kernel(
    counts_ptr,
    slots_ptr,
    predict_ptr,
    index_ptr,
    counts_row_stride: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    VOCAB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, WIDTH_PAD)
    live = column < WIDTH
    picked = tl.load(index_ptr + row * WIDTH + column, live, other=-1).to(tl.int64)
    accepted = live & (picked >= 0)
    token = tl.load(predict_ptr + picked, accepted, other=0).to(tl.int64)
    counted = accepted & (token >= 0) & (token < VOCAB)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    tl.atomic_add(
        counts_ptr + slot * counts_row_stride + token, 1, sem="relaxed", mask=counted
    )


def accumulate_accepted_counts(
    counts: torch.Tensor,
    slots: torch.Tensor,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
) -> None:
    """``counts[slot, predict[i]] += 1`` for every accepted index ``i`` of each request.

    One launch replaces the validity mask, clamp, casts, gather and the pool
    index expansion in front of ``accumulate_counts_inplace``. Rejected
    entries (``-1``) and token ids outside the vocabulary add nothing.

    Args:
        counts: Int32 ``[pool, vocab]`` token counts, updated in place.
        slots: Int32/int64 ``[bs]`` request pool slots.
        predict: Int32 ``[>= bs * width]`` verified tokens.
        accept_index: Int32 ``[bs, width]`` flattened ``predict`` indices, ``-1`` where rejected.

    Returns:
        None. ``counts`` is updated in place.

    Raises:
        ValueError: A tensor has another dtype, layout or device than the kernel reads.
    """
    bs, width = accept_index.shape
    if counts.ndim != 2 or counts.dtype != torch.int32 or not counts.is_cuda:
        raise ValueError("counts must be a CUDA int32 [pool, vocab] tensor")
    if predict.dtype != torch.int32 or accept_index.dtype != torch.int32:
        raise ValueError("predict and accept_index must be int32")
    if slots.dtype not in (torch.int32, torch.int64) or slots.shape != (bs,):
        raise ValueError(f"slots must be an int32/int64 [{bs}] tensor")
    if (
        not accept_index.is_contiguous()
        or predict.stride(0) != 1
        or predict.shape[0] < bs * width
    ):
        raise ValueError("verification buffers do not cover the batch")
    if bs == 0:
        return
    _accepted_counts_kernel[(bs,)](
        counts,
        slots,
        predict,
        accept_index,
        counts_row_stride=counts.stride(0),
        WIDTH=width,
        WIDTH_PAD=triton.next_power_of_2(width),
        VOCAB=counts.shape[1],
        num_warps=1,
    )
