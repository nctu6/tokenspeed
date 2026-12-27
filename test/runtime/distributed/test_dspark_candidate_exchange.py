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
"""The DSpark block step gathers its candidates through the Lamport exchange.

Four GPUs: the exchange path must produce exactly the tokens of the NCCL
all-gather path (greedy and Gumbel-sampled), eagerly and in a replayed CUDA
graph, and the step kernel's replicas must hold identical candidates.
"""

import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.ops.sampling.triton import (
    dspark_block_candidate_tiles,
    dspark_block_greedy_step,
)

from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
    DSparkCandidateExchange,
    dspark_greedy_workspace,
    sample_dspark_block_greedy,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")

WORLD = 4
LOCAL_VOCAB = 8100
RANK_DIM = 32
BLOCK = 6
MAX_ROWS = 96


def _worker(rank, port, errors):
    try:
        _worker_main(rank, port)
    except Exception:  # noqa: BLE001
        import traceback

        errors[rank] = traceback.format_exc()


def _worker_main(rank, port):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=WORLD,
    )
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    group = tuple(range(WORLD))
    pg_manager.init_process_group(group)
    global_server_args_dict["mapping"] = Mapping(
        rank=rank, world_size=WORLD, attn_tp_size=WORLD
    )
    global_server_args_dict["chunked_prefill_size"] = 8192
    global_server_args_dict["max_prefill_tokens"] = 8192
    global_server_args_dict["max_model_len"] = 4096
    global_server_args_dict["force_deterministic_rsag"] = True

    tiles = dspark_block_candidate_tiles(LOCAL_VOCAB)
    assert DSparkCandidateExchange.supported(WORLD, MAX_ROWS, tiles)
    exchange = DSparkCandidateExchange(group, WORLD, MAX_ROWS, tiles, device)

    torch.manual_seed(7)  # replicated tables, identical on every rank
    embedding = SimpleNamespace(
        weight=torch.randn(WORLD * LOCAL_VOCAB, RANK_DIM, device=device).bfloat16()
    )
    torch.manual_seed(100 + rank)  # this rank's vocabulary shard
    shard = SimpleNamespace(
        num_org_elements=LOCAL_VOCAB,
        num_added_elements=0,
        org_vocab_start_index=rank * LOCAL_VOCAB,
    )
    projection = SimpleNamespace(
        weight=torch.randn(LOCAL_VOCAB, RANK_DIM, device=device).bfloat16(),
        shard_indices=shard,
    )
    markov = SimpleNamespace(embedding=embedding, projection=projection)
    lm_head = SimpleNamespace(shard_indices=shard)

    def run(rows, logits, bonus, sampling, use_exchange):
        candidates, partials = dspark_greedy_workspace(
            WORLD, MAX_ROWS, LOCAL_VOCAB, device
        )
        output = torch.full((rows, BLOCK), -1, dtype=torch.int32, device=device)
        sample_dspark_block_greedy(
            logits,
            bonus,
            markov,
            lm_head,
            group,
            candidates,
            partials,
            output,
            sampling,
            exchange if use_exchange else None,
        )
        return output

    for rows in (1, 6, 24, 48, 96):
        torch.manual_seed(500 + rows)  # same anchors on every rank
        bonus = torch.randint(
            0, WORLD * LOCAL_VOCAB, (rows,), device=device, dtype=torch.int32
        )
        torch.manual_seed(900 + rows * 10 + rank)
        logits = torch.randn(rows, BLOCK, LOCAL_VOCAB, device=device)
        seeds = torch.arange(rows, device=device, dtype=torch.int64) + 1000
        temps = torch.full((rows,), 0.7, device=device)
        positions = torch.arange(rows, device=device, dtype=torch.int64) * 3
        for sampling in (None, (seeds, temps, positions)):
            expected = run(rows, logits, bonus, sampling, False)
            got = run(rows, logits, bonus, sampling, True)
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

    # Graph replay with fresh inputs each time.
    rows = 48
    bonus = torch.randint(
        0, WORLD * LOCAL_VOCAB, (rows,), device=device, dtype=torch.int32
    )
    dist.broadcast(bonus, 0)
    logits = torch.randn(rows, BLOCK, LOCAL_VOCAB, device=device)
    candidates, partials = dspark_greedy_workspace(WORLD, MAX_ROWS, LOCAL_VOCAB, device)
    output = torch.empty(rows, BLOCK, dtype=torch.int32, device=device)
    sample_dspark_block_greedy(
        logits,
        bonus,
        markov,
        lm_head,
        group,
        candidates,
        partials,
        output,
        None,
        exchange,
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sample_dspark_block_greedy(
            logits,
            bonus,
            markov,
            lm_head,
            group,
            candidates,
            partials,
            output,
            None,
            exchange,
        )
    for step in range(4):
        logits.normal_()
        bonus.copy_((bonus + 11) % (WORLD * LOCAL_VOCAB))
        dist.broadcast(bonus, 0)
        graph.replay()
        expected = run(rows, logits, bonus, None, False)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    # The step kernel's replicas hold the same candidates.
    partial = torch.zeros(rows, WORLD, tiles, dtype=torch.int64, device=device)
    previous = torch.zeros(WORLD, rows, tiles, dtype=torch.int64, device=device)
    dspark_block_greedy_step(
        logits,
        0,
        bonus,
        previous,
        embedding.weight,
        projection.weight,
        shard.org_vocab_start_index,
        LOCAL_VOCAB,
        partial,
        torch.empty(rows, BLOCK, dtype=torch.int32, device=device),
        replicas=WORLD,
    )
    for copy in range(1, WORLD):
        assert torch.equal(partial[:, copy], partial[:, 0])
    assert (partial[:, 0] != 0).all()

    # Contract errors are loud.
    with pytest.raises(ValueError, match="outside"):
        exchange.gather(MAX_ROWS + 1, previous)
    with pytest.raises(ValueError, match=r"\[tp, rows, tiles\]"):
        exchange.gather(rows, previous[:, : rows - 1])
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


def test_lamport_candidate_exchange_matches_nccl_gather():
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"Need {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    errors = mp.Manager().dict()
    mp.spawn(_worker, args=(port, errors), nprocs=WORLD, join=True)
    if errors:
        raise RuntimeError("\n".join(f"Rank {r}: {e}" for r, e in errors.items()))
