#!/usr/bin/env bash
#
# qwen2.5-vl-3b_lora.sh -- Qwen2.5-VL-3B-Instruct with the ComicsPAP LoRA (VLR-CVC, r=8, LM q/v)
# =============================================================================
#
# Knobs: scripts/lora_common.sh. Requests pick the adapter with "lora_path".
#
# Usage:
#   ./scripts/qwen2.5-vl-3b_lora.sh
#   CUDA_DEVICES=7 HOST_PORT=18778 ./scripts/qwen2.5-vl-3b_lora.sh

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lora_common.sh
source "$SCRIPT_DIR/lora_common.sh"

MODEL_PATH="${MODEL_PATH:-/models/Qwen/Qwen2.5-VL-3B-Instruct}"
LORA_MODULES="${LORA_MODULES:-comics=/models/LORA/VLR-CVC/Qwen2.5-VL-3B-Instruct-lora-ComicsPAP}"

lora_serve qwen2.5-vl-3b_lora
