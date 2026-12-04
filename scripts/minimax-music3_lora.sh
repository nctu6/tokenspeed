#!/usr/bin/env bash
#
# minimax-music3_lora.sh -- MiniMax-Music3 with the "fiona crapple" LM LoRA
# (terminusresearch, r=64, Qwen3-8B AR stage: q k v o gate up down)
# =============================================================================
#
# The adapter is fused into the language model's weights at load
# (--lora language_model=PATH), so every request uses it; put the trigger
# words "fiona crapple" in the caption ("instructions"). All other knobs are
# those of scripts/minimax-music3.sh.
#
#   LORA_PATH   default: .../checkpoint-500/pytorch_lora_weights.safetensors
#               (checkpoint-250 is the milder one)
#   LORA_SCALE  default: 1.0 (the model card also shows 0.25-0.75)
#
# Usage:
#   ./scripts/minimax-music3_lora.sh
#   CUDA_DEVICES=7 NUM_GPUS=1 RESIDENCY=single ENABLE_CPU_OFFLOAD=0 ./scripts/minimax-music3_lora.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
LORA_PATH="${LORA_PATH:-/models/LORA/terminusresearch/minimax-music3-lm-lora-fiona-crapple/checkpoint-500/pytorch_lora_weights.safetensors}"
LORA_SCALE="${LORA_SCALE:-1.0}"
exec "$SCRIPT_DIR/minimax-music3.sh" --lora "language_model=$LORA_PATH" --lora-scale "$LORA_SCALE" "$@"
