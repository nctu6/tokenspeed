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

"""Configuration of Muse Glimmer checkpoints (``muse_glimmer``).

The checkpoint's ``config.json`` names a ``muse_glimmer_text`` decoder and a
``muse_glimmer_vision`` encoder; transformers has no such types, so these
classes carry the fields the runtime reads (models/muse_glimmer.py).
"""

from __future__ import annotations

from transformers.configuration_utils import PretrainedConfig

FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"


class MuseGlimmerTextConfig(PretrainedConfig):
    """The dense decoder: Gemma2-style sandwich norms, gated attention, iRoPE.

    Sliding layers rotate with ``layer_rope_theta`` (NEOX layout); full layers
    have no positional encoding (theta 0).
    """

    model_type = "muse_glimmer_text"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        required = (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "rms_norm_eps",
            "post_norm_eps",
            "qk_scale_factor",
            "output_multiplier",
            "final_logit_softcapping",
            "sliding_window",
            "layer_types",
            "layer_rope_theta",
            "max_position_embeddings",
            "hidden_activation",
        )
        missing = [name for name in required if getattr(self, name, None) is None]
        if missing:
            raise ValueError(f"Muse Glimmer text config lacks {missing}")
        self.layer_types = list(self.layer_types)
        self.layer_rope_theta = [float(theta) for theta in self.layer_rope_theta]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must cover every decoder layer")
        if len(self.layer_rope_theta) != self.num_hidden_layers:
            raise ValueError("layer_rope_theta must cover every decoder layer")
        if set(self.layer_types) - {FULL_ATTENTION, SLIDING_ATTENTION}:
            raise ValueError("Muse Glimmer attends over full or sliding windows")
        for layer_id, layer_type in enumerate(self.layer_types):
            if (self.layer_rope_theta[layer_id] == 0.0) != (
                layer_type == FULL_ATTENTION
            ):
                raise ValueError(
                    f"layer {layer_id} is {layer_type} but carries RoPE base "
                    f"{self.layer_rope_theta[layer_id]}"
                )
        rope = getattr(self, "rope_parameters", None) or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError("Muse Glimmer uses unscaled RoPE")
        if self.hidden_activation != "silu":
            raise ValueError("Muse Glimmer's MLP is SwiGLU (hidden_activation silu)")
        if getattr(self, "attn_logit_softcapping", None):
            raise ValueError("Muse Glimmer has no attention logit softcap")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_key_value_heads must divide num_attention_heads")
        if int(self.sliding_window) <= 0:
            raise ValueError("sliding_window must be positive")

    def uses_rope(self, layer_id: int) -> bool:
        """Whether zero-based decoder layer ``layer_id`` applies RoPE."""
        return self.layer_rope_theta[layer_id] != 0.0


class MuseGlimmerConfig(PretrainedConfig):
    """A Muse Glimmer checkpoint: text decoder plus perception encoder."""

    model_type = "muse_glimmer"
    sub_configs = {"text_config": MuseGlimmerTextConfig}

    def __init__(
        self,
        text_config: dict | MuseGlimmerTextConfig | None = None,
        vision_config: dict | None = None,
        **kwargs,
    ) -> None:
        if isinstance(text_config, dict):
            text_config = MuseGlimmerTextConfig(**text_config)
        self.text_config = text_config
        self.vision_config = dict(vision_config or {})
        super().__init__(**kwargs)
        if self.text_config is not None:
            self.text_config.tie_word_embeddings = False


__all__ = [
    "FULL_ATTENTION",
    "SLIDING_ATTENTION",
    "MuseGlimmerConfig",
    "MuseGlimmerTextConfig",
]
