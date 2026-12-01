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


"""Inference-only dense Qwen2 / Qwen2.5 model compatible with HuggingFace weights.

Qwen2 is the dense Llama layout with a bias on the Q, K and V projections
(none on the output projection) and, for the small checkpoints, embeddings
tied to the LM head. Sliding-window checkpoints (``use_sliding_window``) are
refused rather than served with full attention.
"""

from __future__ import annotations

from torch import nn
from transformers import Qwen2Config

from tokenspeed.runtime.models.llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
)
from tokenspeed.runtime.utils import add_prefix


class Qwen2Attention(LlamaAttention):
    def projection_biases(self, config: Qwen2Config) -> tuple[bool, bool]:
        return True, False


class Qwen2DecoderLayer(LlamaDecoderLayer):
    attention_cls: type[Qwen2Attention] = Qwen2Attention

    def resolve_attn(self, prefix: str) -> nn.Module:
        if getattr(self.config, "use_sliding_window", False):
            raise NotImplementedError(
                "Qwen2 checkpoints with use_sliding_window are not supported"
            )
        return self.attention_cls(
            config=self.config,
            mapping=self.mapping,
            hidden_size=self.config.hidden_size,
            num_heads=self.config.num_attention_heads,
            num_kv_heads=self.config.num_key_value_heads,
            layer_id=self.layer_id,
            quant_config=self.quant_config,
            prefix=add_prefix("self_attn", prefix),
            sliding_window_size=-1,
        )


class Qwen2Model(LlamaModel):
    layer_cls = Qwen2DecoderLayer


class Qwen2ForCausalLM(LlamaForCausalLM):
    model_cls = Qwen2Model
    # Every sequence mixer is a PagedAttention, which honors ctx.packed_decode.
    supports_packed_decode = True


EntryClass = Qwen2ForCausalLM
