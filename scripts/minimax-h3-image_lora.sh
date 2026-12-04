#!/usr/bin/env bash
#
# minimax-h3-image_lora.sh -- MiniMax-H3-Image with the Character Swap V1 LoRA
# (akatz-ai, r=16, DiT attention + MLP)
# =============================================================================
#
# The adapter is fused into the DiT weights at load (--lora transformer=PATH),
# so every request uses it. Edit with the source as <Picture 1> and the
# character reference as <Picture 2> (POST /v1/images/edits). All other knobs
# are those of scripts/minimax-h3-image.sh.
#
#   LORA_PATH   default: .../h3_image_character_swap_v1.safetensors
#   LORA_SCALE  default: 1.0 (the strength the model card uses)
#
# Usage:
#   ./scripts/minimax-h3-image_lora.sh
#   CUDA_DEVICES=7 NUM_GPUS=1 ENABLE_CPU_OFFLOAD=1 ./scripts/minimax-h3-image_lora.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
LORA_PATH="${LORA_PATH:-/models/LORA/akatz-ai/MiniMax-H3-Image-Character-Swap-LoRA/h3_image_character_swap_v1.safetensors}"
LORA_SCALE="${LORA_SCALE:-1.0}"
exec "$SCRIPT_DIR/minimax-h3-image.sh" --lora "transformer=$LORA_PATH" --lora-scale "$LORA_SCALE" "$@"
