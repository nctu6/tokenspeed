#!/usr/bin/env bash
#
# qwen-image-edit-2511_lora.sh -- Qwen-Image-Edit-2511 with the fal Multiple-Angles LoRA
# (r=16, QwenImage DiT attention, MLP and modulation)
# =============================================================================
#
# `tokenspeed serve` routes the Diffusers QwenImageEditPlusPipeline checkpoint to
# entrypoints/qwen_image_http.py (POST /v1/images/edits). The adapter is fused
# into the DiT at load (--lora transformer=PATH), so every request uses it.
# Prompts follow the LoRA's format: "<sks> [azimuth] [elevation] [distance]",
# e.g. "<sks> front-left quarter view elevated shot medium shot".
#
#   MODEL_PATH          default: /models/Qwen/Qwen-Image-Edit-2511 (54 GB, BF16)
#   LORA_PATH           default: the fal Multiple-Angles .safetensors
#   LORA_SCALE          default: 1.0
#   SERVED_MODEL_NAME   default: test
#   HOST_PORT           default: 8783 (the script exits if it is in use)
#   CUDA_DEVICES        default: 6 (one GPU)
#   ENABLE_CPU_OFFLOAD  default: 0 (all weights resident on a 96 GB GPU);
#                       1 uses Diffusers' model CPU offload for smaller GPUs
#   VENV_DIR            default: ./.venv
#
# Edit probe:
#   curl -sS -X POST "http://127.0.0.1:${HOST_PORT}/v1/images/edits" \
#     -F 'prompt=<sks> back-left quarter view eye-level shot medium shot' \
#     -F seed=0 -F image=@input.png
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
MODEL_PATH="${MODEL_PATH:-/models/Qwen/Qwen-Image-Edit-2511}"
LORA_PATH="${LORA_PATH:-/models/LORA/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA/qwen-image-edit-2511-multiple-angles-lora.safetensors}"
LORA_SCALE="${LORA_SCALE:-1.0}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-test}"
HOST_PORT="${HOST_PORT:-8783}"
CUDA_DEVICES="${CUDA_DEVICES:-6}"
ENABLE_CPU_OFFLOAD="${ENABLE_CPU_OFFLOAD:-0}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
if (exec 3<>"/dev/tcp/127.0.0.1/${HOST_PORT}") 2>/dev/null; then
    echo "ERROR: port ${HOST_PORT} is already in use; set HOST_PORT." >&2
    exit 1
fi
if [[ "$(awk -F',' '{print NF}' <<<"$CUDA_DEVICES")" -ne 1 ]]; then
    echo "ERROR: Qwen-Image-Edit serves on one GPU; CUDA_DEVICES=$CUDA_DEVICES" >&2
    exit 1
fi
if [[ ! -f "$MODEL_PATH/model_index.json" ]]; then
    echo "ERROR: $MODEL_PATH/model_index.json not found (set MODEL_PATH)." >&2
    exit 1
fi
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    echo "ERROR: venv not found at $VENV_DIR. Run ./scripts/install.sh first (or set VENV_DIR)." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export FLASHINFER_DISABLE_VERSION_CHECK=1
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
cmd=(
    tokenspeed serve "$MODEL_PATH"
    --served-model-name "$SERVED_MODEL_NAME"
    --host 0.0.0.0
    --port "$HOST_PORT"
    --lora "transformer=$LORA_PATH"
    --lora-scale "$LORA_SCALE"
)
if [[ "$ENABLE_CPU_OFFLOAD" == "0" ]]; then
    cmd+=(--no-cpu-offload)
fi
cmd+=("$@")
exec "${cmd[@]}"
