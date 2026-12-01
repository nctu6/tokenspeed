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

"""Qwen2 checkpoints load their Q/K/V biases and tied embeddings."""

from __future__ import annotations

import os
import sys

import pytest
import torch
from transformers import Qwen2Config

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.models.qwen2 import Qwen2ForCausalLM  # noqa: E402
from tokenspeed.runtime.models.registry import ModelRegistry  # noqa: E402
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")


def _config(**overrides) -> Qwen2Config:
    values = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        use_sliding_window=False,
    )
    values.update(overrides)
    return Qwen2Config(**values)


def _build(monkeypatch, config: Qwen2Config) -> Qwen2ForCausalLM:
    mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "max_model_len", 128)
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            return Qwen2ForCausalLM(config, mapping)
    finally:
        torch.set_default_dtype(old_dtype)


def _hf_weights(config: Qwen2Config) -> dict[str, torch.Tensor]:
    """A Qwen2 checkpoint as HuggingFace names it (biases on q/k/v only)."""
    torch.manual_seed(0)
    h, kv = config.hidden_size, config.num_key_value_heads * (
        config.hidden_size // config.num_attention_heads
    )
    weights = {"model.embed_tokens.weight": (config.vocab_size, h)}
    weights["model.norm.weight"] = (h,)
    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        weights |= {
            f"{p}.self_attn.q_proj.weight": (h, h),
            f"{p}.self_attn.q_proj.bias": (h,),
            f"{p}.self_attn.k_proj.weight": (kv, h),
            f"{p}.self_attn.k_proj.bias": (kv,),
            f"{p}.self_attn.v_proj.weight": (kv, h),
            f"{p}.self_attn.v_proj.bias": (kv,),
            f"{p}.self_attn.o_proj.weight": (h, h),
            f"{p}.mlp.gate_proj.weight": (config.intermediate_size, h),
            f"{p}.mlp.up_proj.weight": (config.intermediate_size, h),
            f"{p}.mlp.down_proj.weight": (h, config.intermediate_size),
            f"{p}.input_layernorm.weight": (h,),
            f"{p}.post_attention_layernorm.weight": (h,),
        }
    return {
        name: torch.randn(shape, dtype=torch.bfloat16)
        for name, shape in weights.items()
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the model builds on CUDA")
def test_checkpoint_biases_and_tied_head_load(monkeypatch):
    config = _config()
    model = _build(monkeypatch, config)
    weights = _hf_weights(config)
    model.load_weights(weights.items())

    attn = model.model.layers[1].self_attn
    assert attn.o_proj.bias is None
    q, k, v = attn.qkv_proj.bias.split([attn.q_size, attn.kv_size, attn.kv_size])
    prefix = "model.layers.1.self_attn"
    for loaded, name in ((q, "q_proj"), (k, "k_proj"), (v, "v_proj")):
        torch.testing.assert_close(
            loaded.cpu(), weights[f"{prefix}.{name}.bias"], rtol=0, atol=0
        )
    assert model.lm_head is model.model.embed_tokens


def test_registry_resolves_qwen2_and_refuses_sliding_windows(monkeypatch):
    model_cls, _ = ModelRegistry.resolve_model_cls(["Qwen2ForCausalLM"])
    assert model_cls is Qwen2ForCausalLM
    if not torch.cuda.is_available():
        pytest.skip("the model builds on CUDA")
    with pytest.raises(NotImplementedError, match="use_sliding_window"):
        _build(monkeypatch, _config(use_sliding_window=True))
