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

"""CUDA-IPC Lamport one-shot all-reduce + mHC post + shifted pre-mix RMSNorm.

The fused boundary for hosts without NVLS multicast (no MNNVL workspace). It
must equal the unfused sequence the model runs there: Lamport all-reduce, the
Triton hc=4 post, then the shifted pre-mix layer norm, including under CUDA
graph replay and for row counts that make the kernel loop over several tokens
per thread.

Normal one-GPU pytest runs skip this file. Exercise it with:
``torchrun --standalone --nproc-per-node=4 -m pytest -q <this file>``.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist

HIDDEN, EPS, MAXTOK = 5120, 1e-6, 512


def _world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


pytestmark = pytest.mark.skipif(
    _world_size() not in {2, 4, 8},
    reason="launch with torchrun world size 2, 4 or 8",
)

_state: dict = {}


def _setup():
    if not _state:
        from tokenspeed_kernel.ops.communication import trtllm as comm
        from tokenspeed_kernel.thirdparty.cuda.trtllm import (
            trtllm_create_ipc_workspace_for_all_reduce_fusion,
        )

        lrank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(lrank)
        if not dist.is_initialized():
            dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        _, ws = trtllm_create_ipc_workspace_for_all_reduce_fusion(
            rank, world, MAXTOK, HIDDEN, group=dist.group.WORLD
        )
        manager = comm.TrtllmFusionWorkspaceManager()
        manager.initialized = True
        manager.rank, manager.world_size = rank, world
        manager.max_token_num, manager.hidden_dim = MAXTOK, HIDDEN
        manager.use_fp32_lamport = False
        manager.workspace_tensor = ws
        manager.mnnvl_workspace = None
        _state.update(
            comm=comm,
            rank=rank,
            world=world,
            ws=ws,
            manager=manager,
            device=torch.device("cuda", lrank),
        )
    return _state


@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize("tokens", [1, 6, 8, 24, 48, 128, 129, 384])
def test_ipc_mhc_matches_unfused_sequence(tokens, pdl, monkeypatch):
    from tokenspeed_kernel import platform
    from tokenspeed_kernel.ops.residual.triton import (
        mhc_pre_layer_norm_hc4,
        triton_mhc_post,
    )
    from tokenspeed_kernel.thirdparty.cuda.trtllm import trtllm_allreduce_fusion

    st = _setup()
    comm, rank, world, device = st["comm"], st["rank"], st["world"], st["device"]
    monkeypatch.setattr(comm, "_manager_for_group", lambda group: st["manager"])
    monkeypatch.setattr(platform, "pdl_enabled", lambda: pdl)

    torch.manual_seed(321 + rank)
    x = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device=device)
    residual = torch.randn(tokens, 4, HIDDEN, dtype=x.dtype, device=device)
    post, pre = [torch.rand(tokens, 4, device=device) for _ in range(2)]
    comb = torch.randn(tokens, 4, 4, device=device).softmax(-1)
    weight = torch.randn(HIDDEN, dtype=x.dtype, device=device)

    assert comm.supports_allreduce_mhc_post_norm(x, weight, dist.group.WORLD)

    def fused():
        return comm.allreduce_mhc_post_norm(
            x, residual, post, comb, pre, weight, EPS, dist.group.WORLD
        )

    fused()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fused()
    assert st["manager"].graph_consumed

    for step in range(4):
        x.normal_().add_(rank + step)
        reduced = torch.empty_like(x)
        trtllm_allreduce_fusion(
            x,
            world,
            rank,
            tokens,
            HIDDEN,
            st["ws"],
            trigger_completion_at_end=True,
            fp32_acc=False,
            pattern_code=0,
            allreduce_out=reduced,
            launch_with_pdl=pdl,
            use_oneshot=True,
        )
        expected_residual = triton_mhc_post(reduced, residual, post, comb)
        expected_norm = torch.empty_like(x)
        mhc_pre_layer_norm_hc4(pre, expected_residual, weight, expected_norm, eps=EPS)
        graph.replay()
        torch.testing.assert_close(result[0], expected_residual, rtol=0.008, atol=1e-5)
        torch.testing.assert_close(result[1], expected_norm, rtol=0.008, atol=0.001)


def test_ipc_mhc_rejects_unsupported_shapes(monkeypatch):
    st = _setup()
    comm, device = st["comm"], st["device"]
    monkeypatch.setattr(comm, "_manager_for_group", lambda group: st["manager"])
    weight = torch.randn(HIDDEN, dtype=torch.bfloat16, device=device)
    too_many = torch.empty(MAXTOK + 1, HIDDEN, dtype=torch.bfloat16, device=device)
    assert not comm.supports_allreduce_mhc_post_norm(too_many, weight, dist.group.WORLD)
    fp32 = torch.empty(4, HIDDEN, dtype=torch.float32, device=device)
    assert not comm.supports_allreduce_mhc_post_norm(fp32, weight, dist.group.WORLD)
    st["manager"].use_fp32_lamport = True
    try:
        ok = torch.empty(4, HIDDEN, dtype=torch.bfloat16, device=device)
        assert not comm.supports_allreduce_mhc_post_norm(ok, weight, dist.group.WORLD)
    finally:
        st["manager"].use_fp32_lamport = False
