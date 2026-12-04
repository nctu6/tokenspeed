#!/usr/bin/env bash
#
# gemma4-31b_lora.sh -- Gemma-4-31B-it with the Fable-5 agent distill LoRA (TeichAI, r=32, attn+mlp)
# =============================================================================
#
# Knobs: scripts/lora_common.sh. Requests pick the adapter with "lora_path".
#
# Usage:
#   ./scripts/gemma4-31b_lora.sh
#   CUDA_DEVICES=7 HOST_PORT=18778 ./scripts/gemma4-31b_lora.sh

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lora_common.sh
source "$SCRIPT_DIR/lora_common.sh"

MODEL_PATH="${MODEL_PATH:-/models/google/gemma-4-31B-it}"
LORA_MODULES="${LORA_MODULES:-fable=/models/LORA/TeichAI/Gemma-4-31B-Fable-5-Agent-Distill-LoRA}"
# Gemma-4 prefill graphs fail with prefix caching off (q rows != qo_indptr,
# with or without LoRA; tokenspeed_lora.md), so prefill runs eager.
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:---disable-prefill-graph}"

lora_serve gemma4-31b_lora
