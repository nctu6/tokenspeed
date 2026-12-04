#!/usr/bin/env bash
#
# qwen3.6-35b-a3b_lora.sh -- Qwen3.6-35B-A3B with the heretic dialog LoRA (AlisherAmirbek, r=16, attn + shared expert + routed experts)
# =============================================================================
#
# Knobs: scripts/lora_common.sh. Requests pick the adapter with "lora_path".
#
# Usage:
#   ./scripts/qwen3.6-35b-a3b_lora.sh
#   CUDA_DEVICES=7 HOST_PORT=18778 ./scripts/qwen3.6-35b-a3b_lora.sh

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lora_common.sh
source "$SCRIPT_DIR/lora_common.sh"

MODEL_PATH="${MODEL_PATH:-/models/Qwen/Qwen3.6-35B-A3B}"
LORA_MODULES="${LORA_MODULES:-dialog=/models/LORA/AlisherAmirbek/Qwen3.6-35B-A3B-heretic-dialog-lora}"
# Routed-expert LoRA runs on the Triton BF16 experts.
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:---moe-backend triton}"

lora_serve qwen3.6-35b-a3b_lora
