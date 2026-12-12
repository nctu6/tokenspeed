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

"""Muse Glimmer: config validation and checkpoint name mapping."""

from __future__ import annotations

import pytest
import torch

from tokenspeed.runtime.configs.muse_glimmer_config import (
    MuseGlimmerConfig,
    MuseGlimmerTextConfig,
)

LAYERS = 4
TEXT = dict(
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=LAYERS,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    vocab_size=128,
    rms_norm_eps=1e-5,
    post_norm_eps=1e-8,
    qk_scale_factor=3.87,
    output_multiplier=0.2,
    final_logit_softcapping=20.0,
    sliding_window=16,
    layer_types=["sliding_attention"] * 3 + ["full_attention"],
    layer_rope_theta=[5e5, 5e5, 5e5, 0],
    max_position_embeddings=256,
    hidden_activation="silu",
    rope_parameters={"rope_theta": 5e5, "rope_type": "default"},
)


def _config(**text_overrides) -> MuseGlimmerConfig:
    return MuseGlimmerConfig(
        text_config={**TEXT, **text_overrides},
        vision_config={"hidden_size": 32},
        architectures=["MuseGlimmerForConditionalGeneration"],
    )


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"layer_rope_theta": [5e5, 5e5, 5e5, 5e5]}, "full_attention but carries"),
        ({"layer_rope_theta": [5e5] * 3}, "layer_rope_theta must cover"),
        ({"hidden_activation": "gelu"}, "SwiGLU"),
        (
            {
                "rope_parameters": {
                    "rope_type": "linear",
                    "factor": 2.0,
                    "rope_theta": 5e5,
                }
            },
            "unscaled RoPE",
        ),
        (
            {"layer_types": ["chunked_attention"] * 3 + ["full_attention"]},
            "full or sliding",
        ),
        ({"post_norm_eps": None}, "post_norm_eps"),
    ],
)
def test_config_refuses_what_the_model_does_not_implement(overrides, error):
    with pytest.raises(ValueError, match=error):
        _config(**overrides)


def test_config_keeps_the_decoder_fields():
    text = _config().text_config
    assert isinstance(text, MuseGlimmerTextConfig)
    assert [text.uses_rope(i) for i in range(LAYERS)] == [True, True, True, False]
    assert text.tie_word_embeddings is False


def _model(monkeypatch):
    from tokenspeed.runtime.distributed import Mapping
    from tokenspeed.runtime.models.muse_glimmer import (
        MuseGlimmerForConditionalGeneration,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "max_model_len", 256)
    with torch.device("cuda"):
        return MuseGlimmerForConditionalGeneration(_config(), mapping)


def _checkpoint() -> dict[str, torch.Tensor]:
    """The checkpoint's names, each tensor filled with a distinct value."""
    h, inter, heads, kv, d = 64, 96, 4, 2, 32
    shapes = {
        "model.language_model.embed_tokens.weight": (128, h),
        "model.language_model.norm.weight": (h,),
        "lm_head.weight": (128, h),
        "model.vision_tower.ln_pre.weight": (32,),
        "model.vision_adapter.fc1.weight": (8, 8),
        "model.vision_projection.weight": (h, 8),
    }
    for i in range(LAYERS):
        p = f"model.language_model.layers.{i}."
        shapes.update(
            {
                p + "self_attn.q_proj.weight": (heads * d, h),
                p + "self_attn.k_proj.weight": (kv * d, h),
                p + "self_attn.v_proj.weight": (kv * d, h),
                p + "self_attn.gate_proj.weight": (heads * d, h),
                p + "self_attn.o_proj.weight": (h, heads * d),
                p + "mlp.gate_proj.weight": (inter, h),
                p + "mlp.up_proj.weight": (inter, h),
                p + "mlp.down_proj.weight": (h, inter),
            }
        )
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            shapes[p + norm + ".weight"] = (h,)
    return {
        name: torch.full(shape, float(n + 1) / 64, dtype=torch.bfloat16)
        for n, (name, shape) in enumerate(sorted(shapes.items()))
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="builds the model on a GPU")
def test_checkpoint_names_land_on_their_parameters(monkeypatch):
    model = _model(monkeypatch)
    weights = _checkpoint()
    model.load_weights(weights.items())
    layer = model.model.layers[1]
    attn = layer.self_attn
    p = "model.language_model.layers.1."

    def same(param, name):
        return torch.equal(param.detach().cpu(), weights[name])

    q, k, v = attn.qkv_proj.weight.split([4 * 32, 2 * 32, 2 * 32])
    assert same(q, p + "self_attn.q_proj.weight")
    assert same(k, p + "self_attn.k_proj.weight")
    assert same(v, p + "self_attn.v_proj.weight")
    # The attention's gate_proj is the output gate, not the MLP's gate.
    assert same(attn.output_gate_proj.weight, p + "self_attn.gate_proj.weight")
    gate, up = layer.mlp.gate_up_proj.weight.split([96, 96])
    assert same(gate, p + "mlp.gate_proj.weight")
    assert same(up, p + "mlp.up_proj.weight")
    assert same(
        layer.post_attention_layernorm.weight, p + "post_attention_layernorm.weight"
    )
    assert same(model.lm_head.weight, "lm_head.weight")
    # Full layers have no RoPE; sliding ones do.
    assert model.model.layers[3].self_attn.attn.rotary_emb is None
    assert attn.attn.rotary_emb is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="builds the model on a GPU")
def test_a_missing_or_unknown_tensor_is_an_error(monkeypatch):
    model = _model(monkeypatch)
    weights = _checkpoint()
    del weights["model.language_model.layers.2.self_attn.gate_proj.weight"]
    with pytest.raises(ValueError, match="1 parameter"):
        model.load_weights(weights.items())
    weights = _checkpoint()
    weights["model.language_model.layers.0.self_attn.extra.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="1 tensor"):
        _model(monkeypatch).load_weights(weights.items())


def test_a_multimodal_server_is_refused_until_vision_is_ported():
    from tokenspeed.runtime.distributed import Mapping
    from tokenspeed.runtime.models.muse_glimmer import (
        MuseGlimmerForConditionalGeneration,
    )

    with pytest.raises(NotImplementedError, match="vision encoder"):
        MuseGlimmerForConditionalGeneration(
            _config(), Mapping(rank=0, world_size=1), is_multimodal_active=True
        )
