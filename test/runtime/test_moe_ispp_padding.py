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

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.layers.moe import expert as expert_mod
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.utils.env import global_server_args_dict

register_cuda_ci(est_time=5, suite="runtime-1gpu")

# The alignment the stock FlashInfer TRT-LLM BF16 MoE launcher requires.
_UNQUANT_ALIGNMENT = 128


@dataclass
class _SpecStub:
    intermediate_size: int
    gated: bool


def _padding_stub(intermediate_size: int, tp_size: int = 2, gated: bool = True):
    stub = SimpleNamespace(
        intermediate_size=intermediate_size,
        tp_size=tp_size,
        prefix="model.layers.0.mlp.experts",
        _spec=_SpecStub(intermediate_size=intermediate_size, gated=gated),
    )
    stub._pad_ispp = MoELayer._pad_ispp.__get__(stub)
    apply = MoELayer._apply_trtllm_ispp_padding.__get__(stub)
    return stub, apply


def test_trtllm_ispp_padding_rounds_up_unaligned(monkeypatch):
    monkeypatch.setattr(
        expert_mod,
        "get_moe_backend",
        lambda: SimpleNamespace(value="flashinfer_trtllm"),
    )
    # ispp = 1000 -> padded to 1024 with the unquant kernel's 128 alignment.
    stub, apply = _padding_stub(intermediate_size=2000, tp_size=2)

    apply(_UNQUANT_ALIGNMENT, "test")

    assert stub.intermediate_size == 1024 * 2
    assert stub._spec.intermediate_size == 1024 * 2


def test_trtllm_ispp_padding_noop_when_aligned(monkeypatch):
    monkeypatch.setattr(
        expert_mod,
        "get_moe_backend",
        lambda: SimpleNamespace(value="flashinfer_trtllm"),
    )
    stub, apply = _padding_stub(intermediate_size=1024 * 2, tp_size=2)

    apply(_UNQUANT_ALIGNMENT, "test")

    assert stub.intermediate_size == 1024 * 2
    assert stub._spec.intermediate_size == 1024 * 2


def test_trtllm_ispp_padding_noop_for_other_backends(monkeypatch):
    monkeypatch.setattr(
        expert_mod,
        "get_moe_backend",
        lambda: SimpleNamespace(value="auto"),
    )
    stub, apply = _padding_stub(intermediate_size=2000, tp_size=2)

    apply(_UNQUANT_ALIGNMENT, "test")

    assert stub.intermediate_size == 2000
    assert stub._spec.intermediate_size == 2000


def test_auto_backend_pads_non_gated_experts_for_trtllm(monkeypatch):
    monkeypatch.setattr(
        expert_mod, "get_moe_backend", lambda: SimpleNamespace(value="auto")
    )
    # Nemotron-3 Super at TP2: ispp = 2688 / 2 = 1344 -> 1408, the relu2 kernels' alignment.
    relu2, apply_relu2 = _padding_stub(intermediate_size=2688, tp_size=2, gated=False)
    swiglu, apply_swiglu = _padding_stub(intermediate_size=2688, tp_size=2)

    apply_relu2(_UNQUANT_ALIGNMENT, "test")
    apply_swiglu(_UNQUANT_ALIGNMENT, "test")

    assert relu2.intermediate_size == 1408 * 2
    assert relu2._spec.intermediate_size == 1408 * 2
    assert swiglu.intermediate_size == 2688


@pytest.mark.parametrize(
    "activation, kernel_alignment, ispp, planned",
    [
        # Gated sizes the 64-aligned launcher accepts are not padded.
        ("silu", 64, 64, 64),
        ("swiglu", 64, 192, 192),
        # Other gated sizes pad to the next multiple of 64, not 128.
        ("silu", 64, 96, 128),
        ("silu", 64, 160, 192),
        # Without the 64-aligned launcher, padding stays at 128.
        ("silu", 128, 192, 256),
        # Activations the flashinfer_trtllm unquant kernels do not serve keep 128.
        ("situ", 64, 192, 256),
    ],
)
def test_unquant_padding_follows_the_trtllm_kernel_alignment(
    monkeypatch, activation, kernel_alignment, ispp, planned
):
    monkeypatch.setattr(expert_mod, "TRTLLM_UNQUANT_ISPP_ALIGNMENT", kernel_alignment)
    assert _planned_unquant_ispp(monkeypatch, activation, ispp) == planned


@pytest.mark.parametrize("nvcc, planned", [(False, 256), (True, 192)])
def test_unquant_padding_keeps_128_when_flashinfer_cannot_build_the_launcher(
    monkeypatch, tmp_path, nvcc, planned
):
    adapter = pytest.importorskip(
        "tokenspeed_kernel.thirdparty.flashinfer.trtllm_bf16_moe"
    )
    cpp_ext = pytest.importorskip("flashinfer.jit.cpp_ext")
    # FlashInfer's CUDA home, with or without its nvcc.
    cuda_home = tmp_path / "cuda"
    (cuda_home / "bin").mkdir(parents=True)
    if nvcc:
        (cuda_home / "bin" / "nvcc").write_text("#!/bin/sh\n")
        (cuda_home / "bin" / "nvcc").chmod(0o755)
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: str(cuda_home))
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.delenv("FLASHINFER_NVCC", raising=False)
    adapter.gated_ispp_alignment.cache_clear()
    try:
        alignment = adapter.gated_ispp_alignment()
    finally:
        adapter.gated_ispp_alignment.cache_clear()
    # MoELayer pads to the alignment the kernels registered with at import.
    monkeypatch.setattr(expert_mod, "TRTLLM_UNQUANT_ISPP_ALIGNMENT", alignment)
    assert _planned_unquant_ispp(monkeypatch, "silu", 192) == planned


def test_unquant_padding_uses_the_registered_trtllm_alignment():
    unquant = pytest.importorskip("tokenspeed_kernel.ops.moe.flashinfer")
    from tokenspeed_kernel.registry import KernelRegistry

    alignment = expert_mod.TRTLLM_UNQUANT_ISPP_ALIGNMENT
    assert alignment == unquant.TRTLLM_UNQUANT_ISPP_ALIGNMENT
    for name in (
        "flashinfer_trtllm_unquant_moe_apply",
        "flashinfer_trtllm_unquant_routed_moe_apply",
    ):
        spec = KernelRegistry.get().get_by_name(name)
        if spec is not None:
            assert spec.traits["ispp_alignment"] == frozenset({alignment})


def _planned_unquant_ispp(
    monkeypatch, activation: str, ispp: int, backend: str = "flashinfer_trtllm"
) -> int:
    """Per-rank intermediate size a BF16 MoELayer plans under ``backend``."""
    plans = []
    monkeypatch.setattr(
        expert_mod,
        "get_moe_backend",
        lambda: SimpleNamespace(value=backend),
    )
    monkeypatch.setattr(
        expert_mod,
        "kernel_moe_plan",
        lambda weight_dtype, **kwargs: plans.append(kwargs) or {"solution": "fake"},
    )
    monkeypatch.setattr(expert_mod, "create_layer_weights", lambda *a, **k: None)
    monkeypatch.setitem(global_server_args_dict, "moe_mxfp4_fp8_activation", False)
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    tp_size = 4
    MoELayer(
        top_k=2,
        num_experts=8,
        hidden_size=2048,
        intermediate_size=ispp * tp_size,
        quant_config=None,
        layer_index=0,
        prefix="model.layers.0.mlp.experts",
        tp_rank=0,
        tp_size=tp_size,
        activation=activation,
        activation_situ_beta=1.0 if activation == "situ" else None,
        ep_token_layout=None,
    )
    (plan,) = plans
    return plan["ispp"]


@pytest.mark.parametrize("backend", ["auto", "triton"])
@pytest.mark.parametrize(
    "activation, ispp, planned",
    [
        # gemma-4-26B-A4B at TP4: 704 / 4 = 176 -> 192 for the Triton kernels.
        ("gelu_tanh", 176, 192),
        ("silu", 176, 192),
        # Already a multiple of 32: unchanged.
        ("gelu_tanh", 352, 352),
    ],
)
def test_triton_backends_pad_unquant_ispp_to_32(
    monkeypatch, backend, activation, ispp, planned
):
    assert _planned_unquant_ispp(monkeypatch, activation, ispp, backend) == planned


@pytest.mark.parametrize("activation", ["gelu_tanh", "silu"])
def test_padded_tp_shards_reproduce_the_unpadded_moe(activation):
    """Loading 704 into four 192-wide shards gives the same expert output.

    The loaders shard the checkpoint by the padded partition size, so the
    ranks hold uneven slices of the real intermediate dimension plus a zero
    tail; summing the ranks' outputs (the all-reduce) must equal one rank
    holding the whole expert.
    """
    import torch

    from tokenspeed.runtime.layers.moe.weights.loaders import load_w2, load_w13

    torch.manual_seed(0)
    hidden, inter, tp, padded = 64, 704, 4, 192
    if activation == "gelu_tanh":
        act = lambda t: torch.nn.functional.gelu(t, approximate="tanh")  # noqa: E731
    else:
        act = torch.nn.functional.silu
    gate = torch.randn(inter, hidden, dtype=torch.float64)
    up = torch.randn(inter, hidden, dtype=torch.float64)
    down = torch.randn(hidden, inter, dtype=torch.float64)
    x = torch.randn(5, hidden, dtype=torch.float64)
    reference = (act(x @ gate.T) * (x @ up.T)) @ down.T

    total = torch.zeros_like(reference)
    for rank in range(tp):
        w13 = torch.zeros(2 * padded, hidden, dtype=torch.float64)
        w2 = torch.zeros(hidden, padded, dtype=torch.float64)
        for shard_id, weight in (("w1", gate), ("w3", up)):
            load_w13(
                w13,
                weight,
                shard_id,
                shard_dim=0,
                tp_rank=rank,
                is_bias=False,
                use_presharded_weights=False,
                do_transpose=False,
                tp_size=tp,
            )
        load_w2(
            w2,
            down,
            "w2",
            shard_dim=1,
            tp_rank=rank,
            is_bias=False,
            use_presharded_weights=False,
            do_transpose=False,
            tp_size=tp,
        )
        g, u = w13[:padded], w13[padded:]
        total += (act(x @ g.T) * (x @ u.T)) @ w2.T

    torch.testing.assert_close(total, reference, rtol=1e-12, atol=1e-10)


# 768 intermediate channels at TP4: 192 (1.5 FP8 blocks) per rank.
_FP8_BLOCK, _FP8_TP, _FP8_INTERMEDIATE, _FP8_HIDDEN = 128, 4, 768, 256


def _fp8_block_layer(monkeypatch, backend: str, tp_rank: int):
    plans = []

    def fake_plan(weight_dtype, **kwargs):
        plans.append(kwargs)
        return {"solution": "fake", "apply_kernel_name": "fake"}

    monkeypatch.setattr(
        expert_mod, "get_moe_backend", lambda: SimpleNamespace(value=backend)
    )
    monkeypatch.setattr(expert_mod, "kernel_moe_plan", fake_plan)
    monkeypatch.setitem(global_server_args_dict, "moe_mxfp4_fp8_activation", False)
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    layer = MoELayer(
        top_k=1,
        num_experts=1,
        hidden_size=_FP8_HIDDEN,
        intermediate_size=_FP8_INTERMEDIATE,
        quant_config=Fp8Config(
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[_FP8_BLOCK, _FP8_BLOCK],
        ),
        layer_index=0,
        prefix="model.layers.0.mlp",
        tp_rank=tp_rank,
        tp_size=_FP8_TP,
        ep_token_layout=None,
    )
    (plan,) = plans
    return layer, plan


def _channel_ids(shape: tuple[int, int], dim: int) -> torch.Tensor:
    """FP8 weights whose first two entries across ``dim`` spell channel + 1.

    Digits stay below 100: finite, non-negative E4M3 bytes.
    """
    ids = torch.arange(1, shape[dim] + 1)
    data = torch.zeros(shape, dtype=torch.uint8)
    index = [slice(None), slice(None)]
    for position, digit in enumerate((ids % 100, ids // 100)):
        index[1 - dim] = position
        data[tuple(index)] = digit.to(torch.uint8)
    return data.view(torch.float8_e4m3fn)


def _loaded_channels(weight: torch.Tensor, dim: int) -> torch.Tensor:
    """Checkpoint channels held by the leading slots of ``dim`` (zero tail)."""
    data = weight.view(torch.uint8).to(torch.int64)
    ids = data.select(1 - dim, 0) + 100 * data.select(1 - dim, 1) - 1
    return ids[ids >= 0]


@pytest.mark.parametrize(
    "backend", ["auto", "flashinfer_trtllm", "flashinfer_cutlass", "triton"]
)
def test_fp8_block_scales_follow_each_ranks_channels(monkeypatch, backend):
    """Every channel a rank holds reads its checkpoint block's scale, and the
    ranks hold every channel once, whichever backend runs the layer."""
    blocks, hidden_blocks = (
        _FP8_INTERMEDIATE // _FP8_BLOCK,
        _FP8_HIDDEN // _FP8_BLOCK,
    )
    # Checkpoint tensors of one expert: distinct scales per 128x128 block.
    w1_scale = torch.arange(1.0, 1 + blocks * hidden_blocks).view(blocks, -1)
    w3_scale = w1_scale + 1000
    w2_scale = -w1_scale.T.contiguous()
    loaded, ispps = [], []
    for tp_rank in range(_FP8_TP):
        layer, plan = _fp8_block_layer(monkeypatch, backend, tp_rank)
        w13, w13_scale = layer.w13_weight, layer.w13_weight_scale_inv
        w2, w2_scale_inv = layer.w2_weight, layer.w2_weight_scale_inv
        shape = (_FP8_INTERMEDIATE, _FP8_HIDDEN)
        for shard_id, scale in (("w1", w1_scale), ("w3", w3_scale)):
            w13.weight_loader(w13, _channel_ids(shape, 0), shard_id, 0)
            w13_scale.weight_loader(w13_scale, scale, shard_id, 0)
        w2.weight_loader(w2, _channel_ids(shape[::-1], 1), "w2", 0)
        w2_scale_inv.weight_loader(w2_scale_inv, w2_scale, "w2", 0)

        half = w13.shape[1] // 2
        half_blocks = w13_scale.shape[1] // 2
        for offset, block_offset, scale in (
            (0, 0, w1_scale),
            (half, half_blocks, w3_scale),
        ):
            channels = _loaded_channels(w13.data[0, offset : offset + half], 0)
            local = torch.arange(len(channels))
            assert torch.equal(
                w13_scale.data[0, block_offset + local // _FP8_BLOCK],
                scale[channels // _FP8_BLOCK],
            )
        channels = _loaded_channels(w2.data[0], 1)
        local = torch.arange(len(channels))
        assert torch.equal(
            w2_scale_inv.data[0][:, local // _FP8_BLOCK],
            w2_scale[:, channels // _FP8_BLOCK],
        )
        loaded.append(channels)
        ispps.append((plan["ispp"], layer.intermediate_size // _FP8_TP))
    # The ranks hold every checkpoint channel once, padded to whole blocks.
    assert torch.equal(torch.cat(loaded), torch.arange(_FP8_INTERMEDIATE))
    assert ispps == [(256, 256)] * _FP8_TP


# DeepSeek-V4.1-Flash experts at TP4: 2304 / 4 = 576 channels per rank.
_MXFP4_TP, _MXFP4_INTERMEDIATE, _MXFP4_HIDDEN = 4, 2304, 256


def _mxfp4_layer(monkeypatch, backend: str, tp_rank: int):
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config

    plans = []

    def fake_plan(weight_dtype, **kwargs):
        plans.append(kwargs)
        return {"solution": "fake", "apply_kernel_name": "fake"}

    monkeypatch.setattr(
        expert_mod, "get_moe_backend", lambda: SimpleNamespace(value=backend)
    )
    monkeypatch.setattr(expert_mod, "kernel_moe_plan", fake_plan)
    monkeypatch.setitem(global_server_args_dict, "moe_mxfp4_fp8_activation", False)
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    layer = MoELayer(
        top_k=1,
        num_experts=1,
        hidden_size=_MXFP4_HIDDEN,
        intermediate_size=_MXFP4_INTERMEDIATE,
        quant_config=Mxfp4Config(
            is_checkpoint_mxfp4_serialized=True, quant_method="mxfp4"
        ),
        layer_index=0,
        prefix="model.layers.0.mlp",
        tp_rank=tp_rank,
        tp_size=_MXFP4_TP,
        ep_token_layout=None,
    )
    (plan,) = plans
    return layer, plan


@pytest.mark.parametrize(
    "backend, planned",
    [("flashinfer_cutlass", 640), ("marlin", 576), ("deep_gemm_fp4", 576)],
)
def test_cutlass_mxfp4_pads_ispp_to_its_alignment(monkeypatch, backend, planned):
    """Only an explicit flashinfer_cutlass backend pads 576 to the next
    multiple of the CUTLASS MXFP4 alignment; Marlin keeps the checkpoint size."""
    assert expert_mod.CUTLASS_MXFP4_ISPP_ALIGNMENT == 128
    _, plan = _mxfp4_layer(monkeypatch, backend, tp_rank=0)
    assert plan["ispp"] == planned


def test_deep_gemm_fp4_plans_fp8_activations_without_the_flag(monkeypatch):
    """The DeepGEMM FP8 x FP4 backend always quantizes activations to FP8, so the
    explicit backend plans for them (and Marlin keeps its input dtype)."""
    _, plan = _mxfp4_layer(monkeypatch, "deep_gemm_fp4", tp_rank=0)
    assert plan["internal_activation_dtype"] == "fp8"
    _, marlin_plan = _mxfp4_layer(monkeypatch, "marlin", tp_rank=0)
    assert marlin_plan["internal_activation_dtype"] == "input"


def test_cutlass_mxfp4_padded_shards_hold_every_channel_once(monkeypatch):
    """Packed FP4 bytes and E8M0 group scales shard by the padded partition:
    each rank's leading slots hold consecutive checkpoint channels, the ranks
    together hold each channel once, and the tail stays zero (FP4 code 0)."""
    packed = _MXFP4_INTERMEDIATE // 2
    groups = _MXFP4_INTERMEDIATE // 32
    # Byte i of a w2 row / w13 column carries (i % 251) + 1: nonzero, traceable.
    w13_ckpt = (torch.arange(_MXFP4_INTERMEDIATE) % 251 + 1).to(torch.uint8)
    w13_ckpt = w13_ckpt[:, None].expand(-1, _MXFP4_HIDDEN // 2).contiguous()
    w2_ckpt = (torch.arange(packed) % 251 + 1).to(torch.uint8)
    w2_ckpt = w2_ckpt[None, :].expand(_MXFP4_HIDDEN, -1).contiguous()
    w2_scale_ckpt = (torch.arange(groups) + 1).to(torch.uint8)
    w2_scale_ckpt = w2_scale_ckpt[None, :].expand(_MXFP4_HIDDEN, -1).contiguous()
    rows, bytes_, scales = [], [], []
    for tp_rank in range(_MXFP4_TP):
        layer, plan = _mxfp4_layer(monkeypatch, "flashinfer_cutlass", tp_rank)
        assert plan["ispp"] == 640
        w13, w2, w2_scale = layer.w13_weight, layer.w2_weight, layer.w2_weight_scale
        assert w13.shape[1] == 2 * 640 and w2.shape[2] == 320
        w13.weight_loader(w13, w13_ckpt, "w1", 0)
        w2.weight_loader(w2, w2_ckpt, "w2", 0)
        w2_scale.weight_loader(w2_scale, w2_scale_ckpt, "w2", 0)
        gate = w13.data[0, :640, 0]
        rows.append(gate[gate != 0])
        assert torch.all(gate[len(rows[-1]) :] == 0)
        row = w2.data[0, 0]
        bytes_.append(row[row != 0])
        assert torch.all(row[len(bytes_[-1]) :] == 0)
        scale = w2_scale.data[0, 0]
        scales.append(scale[scale != 0])
    assert torch.equal(torch.cat(rows), w13_ckpt[:, 0])
    assert torch.equal(torch.cat(bytes_), w2_ckpt[0])
    assert torch.equal(torch.cat(scales), w2_scale_ckpt[0])
    # Uneven real slices: 640 channels on ranks 0-2, the remaining 384 on rank 3.
    assert [len(r) for r in rows] == [640, 640, 640, 384]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
