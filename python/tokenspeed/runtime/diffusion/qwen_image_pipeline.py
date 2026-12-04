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

"""Qwen-Image-Edit (2509 / 2511) image editing on the Diffusers pipeline.

The checkpoint is a classic Diffusers ``QwenImageEditPlusPipeline`` (Qwen2.5-VL
conditioner, QwenImage DiT, QwenImage VAE; 54 GB in BF16), resident on one
GPU or under Diffusers' model CPU offload. LoRA adapters are fused into the
DiT at load (``--lora transformer=PATH``, see ``diffusion/lora.py``).
"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass

from tokenspeed.runtime.diffusion.image_config import IMAGE_FORMATS
from tokenspeed.runtime.diffusion.lora import DiffusionLora, apply_loras
from tokenspeed.runtime.utils import get_colorful_logger

logger = get_colorful_logger(__name__)

__all__ = [
    "QWEN_IMAGE_MAX_IMAGES",
    "QwenImageConfig",
    "QwenImageEditPipeline",
    "QwenImageRequest",
    "QwenImageResult",
]

# QwenImageEditPlusPipeline conditions on up to three input images.
QWEN_IMAGE_MAX_IMAGES = 3
_DTYPES = ("bfloat16", "float16", "float32")


@dataclass(frozen=True)
class QwenImageConfig:
    """Serve-time knobs for one Qwen-Image-Edit process.

    ``enable_cpu_offload`` selects Diffusers' model CPU offload (components
    move to the GPU per use) instead of keeping all 54 GB resident.
    """

    model_path: str
    served_model_name: str
    dtype: str
    enable_cpu_offload: bool
    loras: tuple[DiffusionLora, ...]


@dataclass
class QwenImageRequest:
    prompt: str
    # Encoded input images (PNG/JPEG/...), at least one.
    images: list[bytes]
    # None keeps the pipeline's choice (the first image's aspect at ~1 MP).
    width: int | None
    height: int | None
    # None draws a fresh seed per request.
    seed: int | None
    num_inference_steps: int
    true_cfg_scale: float
    negative_prompt: str
    output_format: str


@dataclass
class QwenImageResult:
    image_bytes: bytes
    output_format: str
    width: int
    height: int
    seed: int


class QwenImageEditPipeline:
    """Load once, edit many. ``generate`` is single-flight (internal lock)."""

    def __init__(self, config: QwenImageConfig):
        try:
            from diffusers import QwenImageEditPlusPipeline  # noqa: F401
        except ImportError as exc:
            raise SystemExit(
                "[ts serve] Qwen-Image-Edit needs diffusers with "
                "QwenImageEditPlusPipeline: re-run ./scripts/install.sh\n"
                f"           import error: {exc}"
            ) from exc
        if config.dtype not in _DTYPES:
            raise ValueError(f"dtype={config.dtype!r} must be one of {_DTYPES}")
        self.config = config
        self._lock = threading.Lock()
        self._pipe = None
        self._load()

    def _load(self) -> None:
        import torch
        from diffusers import QwenImageEditPlusPipeline

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen-Image-Edit serve needs a CUDA GPU")
        dtype = getattr(torch, self.config.dtype)
        logger.info(
            f"qwenimage load: path={self.config.model_path} dtype={dtype} "
            f"cpu_offload={self.config.enable_cpu_offload}"
        )
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            self.config.model_path, torch_dtype=dtype
        )
        # Fused before the weights move or get offload hooks.
        apply_loras([pipe], self.config.loras, key_format="peft")
        if self.config.enable_cpu_offload:
            pipe.enable_model_cpu_offload(device="cuda:0")
        else:
            pipe.to("cuda:0")
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe

    def generate(self, req: QwenImageRequest) -> QwenImageResult:
        import secrets

        import torch
        from PIL import Image

        if req.output_format not in IMAGE_FORMATS:
            raise ValueError(
                f"output_format={req.output_format!r} must be one of {sorted(IMAGE_FORMATS)}"
            )
        seed = req.seed if req.seed is not None else secrets.randbits(31)
        images = [Image.open(io.BytesIO(data)).convert("RGB") for data in req.images]
        kwargs = {
            "image": images,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "true_cfg_scale": req.true_cfg_scale,
            "num_inference_steps": req.num_inference_steps,
            "guidance_scale": 1.0,
            "generator": torch.Generator().manual_seed(seed),
        }
        if req.width is not None:
            kwargs["width"], kwargs["height"] = req.width, req.height
        with self._lock, torch.no_grad():
            image = self._pipe(**kwargs).images[0]
        buffer = io.BytesIO()
        image.save(buffer, format=IMAGE_FORMATS[req.output_format])
        return QwenImageResult(
            image_bytes=buffer.getvalue(),
            output_format=req.output_format,
            width=image.width,
            height=image.height,
            seed=seed,
        )

    def shutdown(self) -> None:
        self._pipe = None
