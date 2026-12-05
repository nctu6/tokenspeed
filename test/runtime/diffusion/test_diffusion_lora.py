# Copyright (c) 2026 LightSeek Foundation
# Copyright (c) 2026 UnieAI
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

"""CPU tests for the load-time LoRA fuse of the diffusion pipelines."""

from __future__ import annotations

import copy
import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tokenspeed.runtime.diffusion.lora import (
    DiffusionLora,
    fuse_lora,
    load_lora_factors,
    parse_lora_args,
)


class _Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.down_proj = nn.Linear(2 * width, width, bias=True)


class _LM(nn.Module):
    """Stand-in for a HF causal LM: ``model.layers.N.<proj>`` linears."""

    def __init__(self, width: int, layers: int):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(_Block(width) for _ in range(layers))


def _lora_pair(rank: int, fan_in: int, fan_out: int, gen: torch.Generator):
    lora_a = torch.randn(rank, fan_in, generator=gen)
    lora_b = torch.randn(fan_out, rank, generator=gen)
    return lora_a, lora_b


def test_peft_fuse_matches_the_lora_forward(tmp_path):
    gen = torch.Generator().manual_seed(0)
    width, rank, scale = 16, 4, 0.5
    lm = _LM(width, layers=2)
    base = copy.deepcopy(lm)
    tensors = {}
    pairs = {}
    for layer in range(2):
        for name, fan_in in (("q_proj", width), ("down_proj", 2 * width)):
            lora_a, lora_b = _lora_pair(rank, fan_in, width, gen)
            # SimpleTuner writes the component name in front of the module path.
            key = f"language_model.model.layers.{layer}.{name}"
            tensors[f"{key}.lora_A.weight"] = lora_a
            tensors[f"{key}.lora_B.weight"] = lora_b
            pairs[f"model.layers.{layer}.{name}"] = (lora_a, lora_b)
    path = tmp_path / "lora.safetensors"
    save_file(tensors, str(path))

    lora = DiffusionLora(component="language_model", path=str(path), scale=scale)
    factors, alpha = load_lora_factors(lora, key_format="peft")
    assert alpha is None
    assert sorted(factors) == sorted(pairs)
    assert fuse_lora(lm, factors, scale=scale, network_alpha=alpha) == 4

    modules = dict(base.named_modules())
    for path_name, (lora_a, lora_b) in pairs.items():
        linear = modules[path_name]
        x = torch.randn(3, linear.in_features, generator=gen)
        expected = linear(x) + scale * (x @ lora_a.T) @ lora_b.T
        fused = dict(lm.named_modules())[path_name](x)
        torch.testing.assert_close(fused, expected, atol=1e-5, rtol=1e-5)


def test_network_alpha_scales_by_alpha_over_rank():
    gen = torch.Generator().manual_seed(1)
    linear = nn.Linear(8, 8, bias=False)
    holder = nn.Module()
    holder.proj = linear
    before = linear.weight.detach().clone()
    lora_a, lora_b = _lora_pair(4, 8, 8, gen)
    fuse_lora(holder, {"proj": (lora_a, lora_b)}, scale=2.0, network_alpha=2.0)
    torch.testing.assert_close(
        linear.weight, before + 2.0 * (2.0 / 4) * lora_b @ lora_a, atol=1e-6, rtol=0
    )


def test_bf16_fuse_rounds_once_from_fp32():
    gen = torch.Generator().manual_seed(2)
    holder = nn.Module()
    holder.proj = nn.Linear(32, 32, bias=False).to(torch.bfloat16)
    before = holder.proj.weight.detach().float()
    lora_a, lora_b = _lora_pair(4, 32, 32, gen)
    fuse_lora(holder, {"proj": (lora_a, lora_b)}, scale=1.0, network_alpha=None)
    expected = (before + lora_b @ lora_a).to(torch.bfloat16)
    assert torch.equal(holder.proj.weight, expected)


def test_fuse_rejects_unknown_modules_and_bad_shapes_without_fusing():
    gen = torch.Generator().manual_seed(3)
    lm = _LM(8, layers=1)
    before = {n: p.detach().clone() for n, p in lm.named_parameters()}
    good = _lora_pair(2, 8, 8, gen)
    with pytest.raises(ValueError, match="not an nn.Linear"):
        fuse_lora(
            lm,
            {"model.layers.0.q_proj": good, "model.layers.0.k_proj": good},
            scale=1.0,
            network_alpha=None,
        )
    with pytest.raises(ValueError, match="do not fit"):
        fuse_lora(
            lm,
            {"model.layers.0.q_proj": good, "model.layers.0.down_proj": good},
            scale=1.0,
            network_alpha=None,
        )
    for name, param in lm.named_parameters():
        assert torch.equal(param, before[name]), name


def test_parse_lora_args(tmp_path):
    first = tmp_path / "a.safetensors"
    second = tmp_path / "b.safetensors"
    first.write_bytes(b"")
    second.write_bytes(b"")
    assert parse_lora_args(None, None) == ()
    assert parse_lora_args([f"transformer={first}"], None) == (
        DiffusionLora(component="transformer", path=str(first), scale=1.0),
    )
    assert parse_lora_args(
        [f"transformer={first}", f"transformer_ref={second}"], [0.5, 1.5]
    ) == (
        DiffusionLora(component="transformer", path=str(first), scale=0.5),
        DiffusionLora(component="transformer_ref", path=str(second), scale=1.5),
    )
    with pytest.raises(ValueError, match="one scale per adapter"):
        parse_lora_args([f"transformer={first}"], [1.0, 2.0])
    with pytest.raises(ValueError, match="COMPONENT=PATH"):
        parse_lora_args([str(first)], None)
    with pytest.raises(FileNotFoundError):
        parse_lora_args([f"transformer={tmp_path / 'missing.safetensors'}"], None)


def _raw_h3_lora(cfg: dict, rank: int, gen: torch.Generator) -> dict:
    """An ai-toolkit style H3 LoRA (raw checkpoint names, fused QKV and fc1)."""
    hidden = cfg["hidden_size"]
    inner = cfg["num_attention_heads"] * cfg["attention_head_dim"]
    ffn = cfg["ffn_dim"]
    shapes = {
        "attn.qkv_proj": (hidden, 3 * inner),
        "attn.out_proj": (inner, hidden),
        "mlp.fc1": (hidden, 2 * ffn),
        "mlp.fc2": (ffn, hidden),
    }
    tensors = {}
    stacks = [("blocks", cfg["num_layers"]), ("token_refiner.blocks", 1)]
    for stack, count in stacks:
        for index in range(count):
            for name, (fan_in, fan_out) in shapes.items():
                lora_a, lora_b = _lora_pair(rank, fan_in, fan_out, gen)
                key = f"diffusion_model.{stack}.{index}.{name}"
                tensors[f"{key}.lora_A.weight"] = lora_a.contiguous()
                tensors[f"{key}.lora_B.weight"] = lora_b.contiguous()
    return tensors


def test_minimax_h3_fuse_matches_diffusers_peft(tmp_path):
    pytest.importorskip("peft")
    diffusers = pytest.importorskip("diffusers")
    from diffusers.loaders import MiniMaxH3LoraLoaderMixin

    cfg = dict(
        num_attention_heads=2,
        attention_head_dim=8,
        hidden_size=16,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=24,
        in_channels=4,
        audio_in_channels=4,
        text_dim=16,
        freq_dim=16,
        time_embed_hidden_dim=16,
        time_embed_dim=8,
    )
    torch.manual_seed(0)
    model = diffusers.MiniMaxH3Transformer3DModel(**cfg)
    reference = copy.deepcopy(model)
    tensors = _raw_h3_lora(cfg, rank=4, gen=torch.Generator().manual_seed(4))
    path = tmp_path / "h3_lora.safetensors"
    save_file(tensors, str(path))
    scale = 0.75

    lora = DiffusionLora(component="transformer", path=str(path), scale=scale)
    factors, alpha = load_lora_factors(lora, key_format="minimax_h3")
    # qkv_proj splits into to_q/to_k/to_v: 4 raw modules -> 6 linears per block.
    assert fuse_lora(model, factors, scale=scale, network_alpha=alpha) == 3 * 6

    state_dict = MiniMaxH3LoraLoaderMixin.lora_state_dict(str(path))
    reference.load_lora_adapter(state_dict, prefix="transformer", adapter_name="x")
    reference.fuse_lora(lora_scale=scale)
    reference.unload_lora()
    fused = dict(model.named_parameters())
    for name, param in reference.named_parameters():
        torch.testing.assert_close(fused[name], param, atol=1e-6, rtol=1e-6)


def test_peft_alpha_comes_from_diffusers_metadata(tmp_path):
    gen = torch.Generator().manual_seed(5)
    lora_a, lora_b = _lora_pair(4, 8, 8, gen)
    path = tmp_path / "lora.safetensors"
    metadata = {
        "transformer.lora_alpha": 2,
        "transformer.r": 4,
        "transformer.use_dora": False,
    }
    save_file(
        {
            "transformer.blocks.0.proj.lora_A.weight": lora_a,
            "transformer.blocks.0.proj.lora_B.weight": lora_b,
        },
        str(path),
        metadata={"lora_adapter_metadata": json.dumps(metadata)},
    )
    lora = DiffusionLora(component="transformer", path=str(path), scale=1.0)
    factors, alpha = load_lora_factors(lora, key_format="peft")
    assert alpha == 2.0 and list(factors) == ["blocks.0.proj"]

    metadata["transformer.rank_pattern"] = {"proj": 2}
    save_file(
        {
            "transformer.blocks.0.proj.lora_A.weight": lora_a,
            "transformer.blocks.0.proj.lora_B.weight": lora_b,
        },
        str(path),
        metadata={"lora_adapter_metadata": json.dumps(metadata)},
    )
    with pytest.raises(NotImplementedError, match="rank_pattern"):
        load_lora_factors(lora, key_format="peft")
