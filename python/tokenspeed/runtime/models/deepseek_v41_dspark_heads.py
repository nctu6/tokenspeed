# SPDX-FileCopyrightText: Copyright (c) 2023 DeepSeek
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-License-Identifier: MIT AND Apache-2.0

"""Tensor-parallel DSpark Markov head and greedy block sampler.

The Markov head keeps the checkpoint's BF16 dtypes: its bigram table is
replicated on every rank so a lookup is a plain gather, and its rank-``R``
projection is sharded over the vocabulary exactly like the LM head, so the
bias of a shard column lands on the rank that owns that column's base logit.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.sampling.triton import (
    dspark_block_candidate_tiles,
    dspark_block_greedy_resolve,
    dspark_block_greedy_step,
)
from torch import nn

from tokenspeed.runtime.distributed.comm_ops import all_gather_single
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)


class DSparkVanillaMarkov(nn.Module):
    """Low-rank token-bigram correction over a vocab-sharded output."""

    def __init__(
        self, embedding: VocabParallelEmbedding, projection: ParallelLMHead
    ) -> None:
        super().__init__()
        if embedding.tp_size != 1:
            raise ValueError("DSpark Markov bigram table must be replicated")
        if embedding.embedding_dim != projection.embedding_dim:
            raise ValueError("DSpark Markov table and projection ranks differ")
        self.embedding = embedding
        self.projection = projection


def dspark_greedy_workspace(
    tp_size: int, max_rows: int, local_vocab: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Allocate the candidate buffers ``sample_dspark_block_greedy`` gathers into.

    Args:
        tp_size: Ranks the LM head is sharded over.
        max_rows: Most rows one call will sample.
        local_vocab: Columns of this rank's head shard.
        device: Device of the draft.

    Returns:
        ``(candidates, partials)``: a ``[2, tp_size, max_rows, tiles]`` int64
        double buffer holding every rank's packed candidates -- consecutive
        steps alternate slots, so a step's programs never overwrite the
        candidates they are still resolving -- and, when the head spans
        several ranks, the ``[max_rows, tiles]`` buffer this rank scores into
        before the gather. A single rank scores straight into its slot, so
        ``partials`` is None.
    """
    tiles = dspark_block_candidate_tiles(local_vocab)
    candidates = torch.empty(
        (2, tp_size, max_rows, tiles), dtype=torch.int64, device=device
    )
    partials = (
        None
        if tp_size == 1
        else torch.empty((max_rows, tiles), dtype=torch.int64, device=device)
    )
    return candidates, partials


class DSparkCandidateExchange:
    """All-gather of the block-step candidates as one Lamport shard exchange.

    A block step gathers a few KB per rank, which NCCL's ring all-gather moves
    in about 14 us per step. The Lamport exchange (``tokenspeed_a2a_lamport``)
    sends channel shard ``j`` of every row to rank ``j``; every channel shard of
    the send buffer here is the same candidates, so rank ``j`` receives each
    peer's candidates stacked as ``[tp, rows, tiles]`` (about 3.5-5.6 us). Every
    bit is preserved, so greedy and Gumbel draws are unchanged.

    The state is collective: build it on every rank of ``group`` in the same
    order, before graph capture, and call ``gather`` on one stream.

    Attributes:
        send: ``[max_rows, tp, tiles]`` int64 buffer the step kernel writes its
            candidates into, ``tp`` copies per row.
    """

    def __init__(
        self,
        group: tuple[int, ...],
        tp_size: int,
        max_rows: int,
        tiles: int,
        device: torch.device,
    ) -> None:
        from tokenspeed_kernel.ops.communication.cuda import (
            TokenSpeedA2ALamportState,
        )

        if not self.supported(tp_size, max_rows, tiles):
            raise ValueError(
                f"The candidate exchange does not serve tp={tp_size}, "
                f"rows={max_rows}, tiles={tiles}"
            )
        self.tp_size = tp_size
        self.max_rows = max_rows
        self.tiles = tiles
        # One int64 candidate is four BF16 channels.
        self.channels = tp_size * tiles * 4
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.state = TokenSpeedA2ALamportState(
            pg_manager.get_device_process_group(group),
            max_rows,
            self.channels,
            device,
            min(128, sms),
        )
        self.send = torch.empty(
            (max_rows, tp_size, tiles), dtype=torch.int64, device=device
        )

    @staticmethod
    def supported(tp_size: int, max_rows: int, tiles: int) -> bool:
        """Whether the Lamport exchange can serve this geometry (NVIDIA only)."""
        from tokenspeed_kernel.platform import current_platform

        return (
            current_platform().is_nvidia
            and tp_size in (2, 4, 8)
            and max_rows >= 1
            and 6 * max_rows * tp_size * tiles <= 2**31 - 1
            # Each [tp, rows, tiles] slot of the gathered buffer must start on
            # 16 bytes.
            and (tp_size * max_rows * tiles) % 2 == 0
        )

    def gather(self, rows: int, gathered: torch.Tensor) -> None:
        """Gather ``send[:rows]`` of every rank into ``gathered[tp, rows, tiles]``."""
        from tokenspeed_kernel.ops.communication.cuda import tokenspeed_a2a_lamport

        if not 0 < rows <= self.max_rows:
            raise ValueError(f"rows {rows} is outside (0, {self.max_rows}]")
        if gathered.dtype != torch.int64 or gathered.shape != (
            self.tp_size,
            rows,
            self.tiles,
        ):
            raise ValueError("gathered must be a [tp, rows, tiles] int64 tensor")
        if gathered.data_ptr() % 16:
            raise ValueError("gathered must be 16-byte aligned")
        sent = self.send[:rows].view(torch.bfloat16).view(rows, self.channels)
        received = gathered.view(torch.bfloat16).view(
            self.tp_size * rows, self.tiles * 4
        )
        tokenspeed_a2a_lamport(self.state, sent, False, received)


def sample_dspark_block_greedy(
    local_base_logits: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    markov_head: DSparkVanillaMarkov,
    lm_head: ParallelLMHead,
    tp_group,
    candidates: torch.Tensor,
    partials: torch.Tensor | None,
    output: torch.Tensor,
    sampling: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    exchange: DSparkCandidateExchange | None = None,
) -> torch.Tensor:
    """Apply the trained Markov correction and sample a fixed block.

    Greedy by default. With ``sampling`` each step instead draws a Gumbel-max
    sample of ``logit / temperature`` with the noise stream the verifier's
    pool-indexed samplers use, so a draft step and the target row that checks
    it share their noise (see ``dspark_block_greedy_step``).

    Args:
        local_base_logits: ``[rows, block, local_vocab]`` FP32 logits of this
            rank's head shard for every block position.
        bonus_token_ids: ``[rows]`` token each block continues from.
        markov_head: Bigram table and projection shard.
        lm_head: Head whose shard geometry the logits follow.
        tp_group: Tensor-parallel group of the head.
        candidates: Gathered-candidate double buffer from
            ``dspark_greedy_workspace``.
        partials: This rank's candidate buffer from
            ``dspark_greedy_workspace``; None on a single rank.
        output: ``[rows, block]`` int32 destination with contiguous columns;
            row strides may include a preceding anchor column. The sampler
            writes only this view, so the drafter can produce proposals directly
            into its final token table without touching the anchor.
        sampling: None for greedy, else per-row ``(seeds, temperatures,
            positions)``; ``positions`` is the Philox offset of block step 0.
        exchange: Lamport candidate exchange that replaces the NCCL all-gather
            of each step; ``partials`` is then unused. None keeps NCCL.

    Returns:
        ``output``, filled in place.
    """
    rows, block, local_vocab = local_base_logits.shape
    shard = lm_head.shard_indices
    if shard.num_added_elements != 0:
        raise ValueError("DSpark greedy sampling needs a head without added vocabulary")
    projection = markov_head.projection
    if (
        projection.shard_indices.org_vocab_start_index != shard.org_vocab_start_index
        or projection.shard_indices.num_org_elements != shard.num_org_elements
    ):
        raise ValueError("DSpark Markov projection is not sharded like the LM head")
    if candidates.ndim != 4 or candidates.shape[0] != 2:
        raise ValueError(
            "DSpark greedy candidates must be a [2, tp, rows, tiles] buffer"
        )
    _, tp_size, capacity, tiles = candidates.shape
    if capacity < rows or (partials is None) != (tp_size == 1):
        raise ValueError("DSpark greedy workspace does not cover the batch")
    if partials is not None and partials.shape != (capacity, tiles):
        raise ValueError("DSpark greedy workspace does not cover the batch")
    if exchange is not None and (
        tp_size == 1
        or exchange.tp_size != tp_size
        or exchange.tiles != tiles
        or exchange.max_rows < rows
    ):
        raise ValueError("DSpark candidate exchange does not match the workspace")
    if exchange is not None and rows == 0:
        # An exchange needs every rank to send a positive row count.
        return output
    slots = [
        candidates[slot].view(-1)[: tp_size * rows * tiles].view(tp_size, rows, tiles)
        for slot in range(2)
    ]
    for step in range(block):
        previous, current = slots[(step - 1) % 2], slots[step % 2]
        if exchange is not None:
            scored = exchange.send[:rows]
        elif partials is None:
            scored = current[0]
        else:
            scored = partials.view(-1)[: rows * tiles].view(rows, tiles)
        dspark_block_greedy_step(
            local_base_logits,
            step,
            bonus_token_ids,
            previous,
            markov_head.embedding.weight,
            projection.weight,
            shard.org_vocab_start_index,
            shard.num_org_elements,
            scored,
            output,
            sampling,
            replicas=tp_size if exchange is not None else 1,
        )
        if exchange is not None:
            exchange.gather(rows, current)
        elif partials is not None:
            all_gather_single(current.view(-1), scored.view(-1), tp_group)
    dspark_block_greedy_resolve(slots[(block - 1) % 2], output, block - 1)
    return output
