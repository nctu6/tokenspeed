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

"""HTTP surface for Qwen-Image-Edit (OpenAI Images API shaped).

* ``POST /v1/images/edits`` (multipart): ``prompt``, one to three ``image``
  files, optional ``size`` ("WxH"; default: the pipeline's choice from the
  first image), ``seed``, ``num_inference_steps`` (default 40),
  ``true_cfg_scale`` (default 4.0), ``negative_prompt`` (default " "),
  ``output_format`` (png | jpeg | webp). The defaults are the checkpoint's
  model-card settings. Returns ``{"created", "data": [{"b64_json"}], ...}``.
* ``GET /health``, ``GET /v1/models``.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from tokenspeed.runtime.diffusion.image_config import IMAGE_FORMATS, parse_image_size
from tokenspeed.runtime.diffusion.lora import add_lora_arguments, parse_lora_args
from tokenspeed.runtime.diffusion.qwen_image_pipeline import (
    QWEN_IMAGE_MAX_IMAGES,
    QwenImageConfig,
    QwenImageEditPipeline,
    QwenImageRequest,
)
from tokenspeed.runtime.utils import get_colorful_logger

logger = get_colorful_logger(__name__)

__all__ = ["create_app", "parse_qwen_image_argv", "request_from_fields", "serve"]

# The VAE downsamples 8x and the DiT packs 2x2 latents.
CANVAS_MULTIPLE = 16
# Model-card settings of Qwen-Image-Edit-2509 / 2511.
DEFAULT_STEPS = 40
DEFAULT_TRUE_CFG_SCALE = 4.0
DEFAULT_NEGATIVE_PROMPT = " "

_KNOWN = frozenset(
    {
        "prompt",
        "model",
        "size",
        "seed",
        "num_inference_steps",
        "true_cfg_scale",
        "negative_prompt",
        "response_format",
        "output_format",
        "n",
    }
)


def parse_qwen_image_argv(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tokenspeed serve (qwenimage)", add_help=False
    )
    parser.add_argument("model", nargs="?", default=None)
    parser.add_argument("--model", dest="model_flag", default=None)
    parser.add_argument("--served-model-name", default="test")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--no-cpu-offload", action="store_true", default=False)
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", "--tp", type=int, default=None)
    parser.add_argument("--trust-remote-code", action="store_true", default=False)
    add_lora_arguments(parser)
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        raise SystemExit(f"qwenimage serve: unsupported flag(s): {' '.join(unknown)}")
    if (args.num_gpus or 1) > 1 or (args.tensor_parallel_size or 1) > 1:
        raise SystemExit("Qwen-Image-Edit serve runs on one GPU")
    args.model = args.model_flag or args.model
    if not args.model:
        raise SystemExit("tokenspeed serve <model> is required for qwenimage")
    return args


def request_from_fields(
    fields: dict[str, Any], images: list[bytes]
) -> QwenImageRequest:
    """Validate request fields (multipart form) into a request."""
    unknown = sorted(set(fields) - _KNOWN)
    if unknown:
        raise ValueError(f"unknown request field(s): {', '.join(unknown)}")
    if fields.get("n") is not None and int(fields["n"]) != 1:
        raise ValueError("one image per request ('n' must be 1)")
    prompt = fields.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("'prompt' must be a non-empty string")
    if not 1 <= len(images) <= QWEN_IMAGE_MAX_IMAGES:
        raise ValueError(f"edits takes 1 to {QWEN_IMAGE_MAX_IMAGES} 'image' files")
    width = height = None
    if fields.get("size") is not None:
        width, height = parse_image_size(str(fields["size"]), CANVAS_MULTIPLE)
    if (fields.get("response_format") or "b64_json") != "b64_json":
        raise ValueError("response_format must be 'b64_json'")
    output_format = str(fields.get("output_format") or "png").lower()
    if output_format == "jpg":
        output_format = "jpeg"
    if output_format not in IMAGE_FORMATS:
        raise ValueError(f"output_format must be one of {sorted(IMAGE_FORMATS)}")
    steps = int(fields.get("num_inference_steps") or DEFAULT_STEPS)
    if steps < 1:
        raise ValueError("num_inference_steps must be positive")
    cfg = float(fields.get("true_cfg_scale") or DEFAULT_TRUE_CFG_SCALE)
    seed = fields.get("seed")
    negative = fields.get("negative_prompt")
    return QwenImageRequest(
        prompt=prompt,
        images=images,
        width=width,
        height=height,
        seed=int(seed) if seed is not None else None,
        num_inference_steps=steps,
        true_cfg_scale=cfg,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT if negative is None else str(negative),
        output_format=output_format,
    )


def create_app(pipeline: QwenImageEditPipeline, served_model_name: str) -> FastAPI:
    import base64

    app = FastAPI(title="TokenSpeed Qwen-Image-Edit server")

    @app.get("/health")
    def health():
        return {"status": "ok", "runtime": "diffusion", "family": "qwenimage"}

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": served_model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "tokenspeed",
                }
            ],
        }

    @app.post("/v1/images/edits")
    async def edits(request: Request):
        form = await request.form()
        fields: dict[str, Any] = {}
        images: list[bytes] = []
        for key, value in form.multi_items():
            if hasattr(value, "read"):
                if key not in {"image", "image[]"}:
                    return JSONResponse(
                        {"error": f"unexpected file field {key!r}; use 'image'"},
                        status_code=400,
                    )
                images.append(await value.read())
            else:
                fields[key] = value
        try:
            req = request_from_fields(fields, images)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        try:
            # Blocking GPU call: keep it off the event loop so /health answers.
            result = await run_in_threadpool(pipeline.generate, req)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            logger.exception("qwenimage generation failed")
            return JSONResponse({"error": str(exc)}, status_code=500)
        return {
            "created": int(time.time()),
            "data": [
                {"b64_json": base64.b64encode(result.image_bytes).decode("ascii")}
            ],
            "size": f"{result.width}x{result.height}",
            "seed": result.seed,
            "output_format": result.output_format,
        }

    return app


def serve(argv: list[str], *, host: str | None = None, port: int | None = None) -> None:
    import uvicorn

    args = parse_qwen_image_argv(argv)
    config = QwenImageConfig(
        model_path=args.model,
        served_model_name=args.served_model_name,
        dtype=args.dtype,
        enable_cpu_offload=not args.no_cpu_offload,
        loras=parse_lora_args(args.lora, args.lora_scale),
    )
    pipeline = QwenImageEditPipeline(config)
    logger.info(
        f"qwenimage server: model={config.model_path} served={config.served_model_name}"
    )
    app = create_app(pipeline, served_model_name=config.served_model_name)
    try:
        uvicorn.run(
            app, host=host or args.host, port=port or args.port, log_level="info"
        )
    finally:
        pipeline.shutdown()
