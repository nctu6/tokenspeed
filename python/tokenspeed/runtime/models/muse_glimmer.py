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

"""Muse Glimmer: a dense decoder with gated attention and iRoPE.

Ported from vLLM's ``models/muse_glimmer.py`` (the HF ``MuseGlimmer``
semantics). Per decoder layer, Gemma2-style sandwich norms around attention
and a SwiGLU MLP::

    h = r + post_attn_norm(attn(input_norm(r)))
    h = h + post_ffn_norm(mlp(pre_ffn_norm(h)))

* Every sandwich norm scales by ``1 + w`` (``GemmaRMSNorm``); the pre-norms
  use ``rms_norm_eps``, the post-norms ``post_norm_eps``.
* Attention: a weightless per-head RMSNorm on q and k before RoPE, then
  ``q *= qk_scale_factor``, softmax scale ``head_dim ** -0.5``, no logit cap.
  The output is gated by ``sigmoid(gate_proj(x))`` of the layer's normed
  input before ``o_proj``.
* Sliding layers rotate (NEOX layout: the HF converter permutes q/k for
  ``rotate_half``) and see ``sliding_window`` tokens; full layers have no
  positional encoding (``layer_rope_theta`` 0).
* Token embeddings pass a weightless RMSNorm (not Gemma's ``sqrt(d)``); the
  final norm scales by ``w`` (no offset).
* Logits: ``lm_head(h) * output_multiplier``, then the final softcap.

The vision encoder is not ported yet: a multimodal server is refused and the
checkpoint's vision tensors are skipped (serve with --language-model-only).
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from tokenspeed.runtime.distributed.comm_ops import all_reduce
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.layernorm import GemmaRMSNorm, RMSNorm, RMSNormNoWeight
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.paged_attention import (
    PagedAttention,
    hf_sliding_window_to_window_left,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.rotary_embedding import get_rope
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.base import BaseCausalLM
from tokenspeed.runtime.models.utils import validate_attention_partition
from tokenspeed.runtime.utils import add_prefix, make_layers
from tokenspeed.runtime.utils.env import global_server_args_dict

SLIDING_ATTENTION = "sliding_attention"

# Checkpoint names of the perception encoder, skipped by the text-only model.
_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)


def _rope_cache_positions(config) -> int:
    """RoPE rows to precompute: the served context, at most the model's."""
    served = global_server_args_dict.get("max_model_len")
    limit = int(config.max_position_embeddings)
    return min(limit, int(served)) if served else limit


class _ScaledHeadNorm(nn.Module):
    """A weightless per-head RMSNorm that multiplies by a constant.

    The attention prologue reads ``weight``, ``weight_offset`` and
    ``variance_epsilon``; an FP32 constant weight carries
    ``qk_scale_factor`` exactly (``x * rsqrt(mean(x^2) + eps) * scale``).
    """

    def __init__(self, head_dim: int, scale: float, eps: float) -> None:
        super().__init__()
        self.register_buffer(
            "weight",
            torch.full((head_dim,), scale, dtype=torch.float32),
            persistent=False,
        )
        self.weight_offset = 0.0
        self.variance_epsilon = eps


class MuseGlimmerMLP(nn.Module):
    """SwiGLU: ``down(silu(gate) * up)``."""

    def __init__(self, config, mapping: Mapping, quant_config, prefix: str) -> None:
        super().__init__()
        dense = mapping.dense
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            tp_rank=dense.tp_rank,
            tp_size=dense.tp_size,
            tp_group=dense.tp_group,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            tp_rank=dense.tp_rank,
            tp_size=dense.tp_size,
            tp_group=dense.tp_group,
            prefix=add_prefix("down_proj", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        gate_up, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(self.act_fn(gate_up))
        return x


class MuseGlimmerAttention(nn.Module):
    """GQA with weightless QK norm, a query scale and a sigmoid output gate."""

    def __init__(
        self,
        config,
        mapping: Mapping,
        layer_id: int,
        rotary_emb,
        quant_config,
        prefix: str,
    ) -> None:
        super().__init__()
        attn = mapping.attn
        self.head_dim = int(config.head_dim)
        validate_attention_partition(
            config.num_attention_heads, config.num_key_value_heads, attn.tp_size
        )
        self.num_heads = config.num_attention_heads // attn.tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // attn.tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            tp_rank=attn.tp_rank,
            tp_size=attn.tp_size,
            tp_group=attn.tp_group,
            prefix=add_prefix("qkv_proj", prefix),
        )
        # The checkpoint's self_attn.gate_proj (renamed so the MLP's
        # gate_proj/up_proj stacking never claims it).
        self.output_gate_proj = ColumnParallelLinear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            tp_rank=attn.tp_rank,
            tp_size=attn.tp_size,
            tp_group=attn.tp_group,
            prefix=add_prefix("output_gate_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            tp_rank=attn.tp_rank,
            tp_size=attn.tp_size,
            tp_group=attn.tp_group,
            prefix=add_prefix("o_proj", prefix),
        )
        eps = config.rms_norm_eps
        self.q_norm = _ScaledHeadNorm(self.head_dim, config.qk_scale_factor, eps)
        self.k_norm = _ScaledHeadNorm(self.head_dim, 1.0, eps)
        sliding = config.layer_types[layer_id] == SLIDING_ATTENTION
        self.attn = PagedAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            logit_cap=0.0,
            sliding_window_size=(
                hf_sliding_window_to_window_left(config.sliding_window)
                if sliding
                else -1
            ),
            # None on full layers (NoPE); the prologue then only normalizes.
            rotary_emb=rotary_emb,
            qk_norm=(self.q_norm, self.k_norm),
        )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states.new_zeros((0, self.o_proj.output_size))
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        output = self.attn(q, k, v, positions, ctx=ctx)
        output = output.reshape(output.shape[0], -1)
        gate, _ = self.output_gate_proj(hidden_states)
        output, _ = self.o_proj(output * torch.sigmoid(gate))
        return output


class MuseGlimmerDecoderLayer(nn.Module):
    """Sandwich norms; each residual add folds into the next norm's fused add."""

    def __init__(
        self,
        config,
        mapping: Mapping,
        layer_id: int,
        rotary_emb,
        quant_config,
        prefix: str,
    ) -> None:
        super().__init__()
        if mapping.attn.tp_size != mapping.dense.tp_size:
            raise ValueError("Muse Glimmer requires attention TP == dense TP")
        self.mapping = mapping
        self.self_attn = MuseGlimmerAttention(
            config,
            mapping,
            layer_id,
            rotary_emb,
            quant_config,
            add_prefix("self_attn", prefix),
        )
        self.mlp = MuseGlimmerMLP(
            config, mapping, quant_config, add_prefix("mlp", prefix)
        )
        size, eps, post_eps = (
            config.hidden_size,
            config.rms_norm_eps,
            config.post_norm_eps,
        )
        self.input_layernorm = GemmaRMSNorm(size, eps=eps)
        self.post_attention_layernorm = GemmaRMSNorm(size, eps=post_eps)
        self.pre_feedforward_layernorm = GemmaRMSNorm(size, eps=eps)
        self.post_feedforward_layernorm = GemmaRMSNorm(size, eps=post_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        ctx: ForwardContext,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The previous layer's post_ffn_norm output still owes its residual
        # add; GemmaRMSNorm(x, residual) adds then normalizes.
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, ctx)
        if self.mapping.attn.tp_size > 1:
            hidden_states = all_reduce(hidden_states, self.mapping.attn.tp_group)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, residual = self.pre_feedforward_layernorm(
            hidden_states, residual
        )
        hidden_states = self.mlp(hidden_states)
        if self.mapping.dense.tp_size > 1:
            hidden_states = all_reduce(hidden_states, self.mapping.dense.tp_group)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        return hidden_states, residual


class MuseGlimmerModel(nn.Module):
    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        attn = mapping.attn
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            tp_rank=attn.tp_rank,
            tp_size=attn.tp_size,
            tp_group=attn.tp_group,
        )
        self.embed_norm = RMSNormNoWeight(config.hidden_size, eps=config.rms_norm_eps)
        max_position = _rope_cache_positions(config)
        # One RoPE cache per base; every rotating layer shares it.
        ropes = {
            theta: get_rope(
                config.head_dim,
                rotary_dim=config.head_dim,
                max_position=max_position,
                base=theta,
                is_neox_style=True,
                rope_scaling=None,
                dtype=torch.float32,
            )
            for theta in sorted({t for t in config.layer_rope_theta if t})
        }
        self.layers = make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: MuseGlimmerDecoderLayer(
                config,
                mapping,
                idx,
                ropes.get(config.layer_rope_theta[idx]),
                quant_config,
                prefix,
            ),
            prefix=add_prefix("layers", prefix),
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor | None = None,
        input_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        # Paged attention takes its write locations from ctx.
        del out_cache_loc, kwargs
        hidden_states = (
            self.get_input_embeddings(input_ids)
            if input_embeds is None
            else input_embeds
        )
        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual, ctx)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states, None


class MuseGlimmerForConditionalGeneration(BaseCausalLM):
    """Muse Glimmer text decoder (vision encoder not ported yet)."""

    model_cls = MuseGlimmerModel

    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        is_multimodal_active: bool = False,
        mm_attention_backend: str | None = None,
    ) -> None:
        del mm_attention_backend
        if is_multimodal_active:
            raise NotImplementedError(
                "Muse Glimmer's vision encoder is not ported yet; serve with "
                "--language-model-only"
            )
        text = config.text_config
        self.output_multiplier = float(text.output_multiplier)
        super().__init__(config=text, mapping=mapping, quant_config=quant_config)

    def resolve_logits_processor(self, config) -> LogitsProcessor:
        # Scale by output_multiplier, then the config's final softcap.
        return self.logits_processor_cls(
            config,
            skip_all_gather=self.mapping.attn.has_dp,
            logit_scale=self.output_multiplier,
            tp_rank=self.mapping.lm_head.tp_rank,
            tp_size=self.mapping.lm_head.tp_size,
            tp_group=self.mapping.lm_head.tp_group,
            attn_tp_size=self.mapping.attn.tp_size,
            dp_lm_head_tp=self.mapping.attn.has_dp and self.mapping.lm_head.has_tp,
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], **kwargs):
        stacked = (
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        )
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        unclaimed: list[str] = []
        for name, tensor in weights:
            if name.startswith(_VISION_PREFIXES):
                continue
            if name.startswith("model.language_model."):
                name = "model." + name[len("model.language_model.") :]
            name = name.replace(".self_attn.gate_proj.", ".self_attn.output_gate_proj.")
            for param_name, shard_name, shard_id in stacked:
                if f".{shard_name}." not in name:
                    continue
                mapped = name.replace(f".{shard_name}.", f".{param_name}.")
                param = params[mapped]
                param.weight_loader(param, tensor, shard_id)
                loaded.add(mapped)
                break
            else:
                if name not in params:
                    unclaimed.append(name)
                    continue
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, tensor)
                loaded.add(name)
        missing = sorted(set(params) - loaded)
        if missing or unclaimed:
            raise ValueError(
                "Muse Glimmer checkpoint does not match the model: "
                f"{len(missing)} parameter(s) not loaded (e.g. {missing[:5]}), "
                f"{len(unclaimed)} tensor(s) unclaimed (e.g. {unclaimed[:5]})"
            )
        return loaded


EntryClass = [MuseGlimmerForConditionalGeneration]
