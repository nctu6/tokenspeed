#!/usr/bin/env bash
#
# qwen3-embedding-8b_lora.sh -- Qwen3-Embedding-8B with a Tibetan LoRA (anicka, r=16, all 7 projections); POST /v1/embeddings
# =============================================================================
#
# Knobs: scripts/lora_common.sh. Requests pick the adapter with "lora_path".
#
# Usage:
#   ./scripts/qwen3-embedding-8b_lora.sh
#   CUDA_DEVICES=7 HOST_PORT=18778 ./scripts/qwen3-embedding-8b_lora.sh

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lora_common.sh
source "$SCRIPT_DIR/lora_common.sh"

MODEL_PATH="${MODEL_PATH:-/models/Qwen/Qwen3-Embedding-8B}"
LORA_MODULES="${LORA_MODULES:-tibetan=/models/LORA/anicka/qwen3-embedding-8b-tibetan-lora}"
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:---is-embedding}"
lora_serve qwen3-embedding-8b_lora
