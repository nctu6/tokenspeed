#!/usr/bin/env bash
#
# qwen3.8-27b_lora.sh -- Qwen3.8-27B with PhalaCloud's LoRA (r=3, o_proj / linear-attn out_proj / down_proj)
# =============================================================================
#
# Knobs: scripts/lora_common.sh. Requests pick the adapter with "lora_path".
#
# Usage:
#   ./scripts/qwen3.8-27b_lora.sh
#   CUDA_DEVICES=7 HOST_PORT=18778 ./scripts/qwen3.8-27b_lora.sh

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lora_common.sh
source "$SCRIPT_DIR/lora_common.sh"

MODEL_PATH="${MODEL_PATH:-/models/Qwen/Qwen3.8-27B}"
LORA_MODULES="${LORA_MODULES:-uncensored=/models/LORA/PhalaCloud/Qwen3.8-27B-Uncensored-LoRA}"

lora_serve qwen3.8-27b_lora
