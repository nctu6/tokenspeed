#!/usr/bin/env bash
#
# minimax-h3_lora.sh -- MiniMax-H3 Ref2VA with the Character Swap LoRA
# (akatz-ai, r=16, DiT attention + MLP; trained on the Ref2VA partition)
# =============================================================================
#
# The adapter is fused into the Ref2VA DiT (--lora transformer_ref=PATH) at
# load, so the server runs TASK_TYPE=ref2va. Provide the source performance as
# <Video 1> and the character reference as <Picture 1>. All other knobs are
# those of scripts/minimax-h3.sh.
#
#   LORA_PATH   default: .../h3_character_swap_v1.5.safetensors (recommended);
#               h3_character_swap_pro4500_1000.safetensors is V1
#   LORA_SCALE  default: 1.0 (the strength the model card uses)
#
# Usage:
#   ./scripts/minimax-h3_lora.sh
#   LORA_PATH=/models/LORA/akatz-ai/MiniMax-H3-Character-Swap-LoRA/h3_character_swap_pro4500_1000.safetensors ./scripts/minimax-h3_lora.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
LORA_PATH="${LORA_PATH:-/models/LORA/akatz-ai/MiniMax-H3-Character-Swap-LoRA/h3_character_swap_v1.5.safetensors}"
LORA_SCALE="${LORA_SCALE:-1.0}"
export TASK_TYPE="${TASK_TYPE:-ref2va}"
export MODEL_VARIANT="${MODEL_VARIANT:-$TASK_TYPE}"
exec "$SCRIPT_DIR/minimax-h3.sh" --lora "transformer_ref=$LORA_PATH" --lora-scale "$LORA_SCALE" "$@"
