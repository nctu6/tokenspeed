#!/usr/bin/env bash
#
# qwen3.5-122b-a10b_lora.sh -- Qwen3.5-122B-A10B with the GM E32 LoRA (cgg507, r=64,
# GDN in_proj_qkv / in_proj_z / out_proj, attention, shared expert, routed experts)
# =============================================================================
#
# The BF16 checkpoint (234 GB) does not fit two 96 GB GPUs, so the weights are
# quantized to block FP8 at load (--quantization fp8). Routed-expert LoRA runs
# on the Triton block-FP8 experts (--moe-backend triton), split over the two
# GPUs by MoE tensor parallelism. Knobs: scripts/lora_common.sh; requests pick
# the adapter with "lora_path".
#
# Usage:
#   ./scripts/qwen3.5-122b-a10b_lora.sh
#   CUDA_DEVICES=6,7 HOST_PORT=18778 ./scripts/qwen3.5-122b-a10b_lora.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lora_common.sh
source "$SCRIPT_DIR/lora_common.sh"
MODEL_PATH="${MODEL_PATH:-/models/Qwen/Qwen3.5-122B-A10B}"
LORA_MODULES="${LORA_MODULES:-gm=/models/LORA/cgg507/Qwen3.5-122B-A10B-GM-E32-LoRA}"
CUDA_DEVICES="${CUDA_DEVICES:-6,7}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:---quantization fp8 --moe-backend triton}"
lora_serve qwen3.5-122b-a10b_lora
