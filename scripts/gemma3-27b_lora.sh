#!/usr/bin/env bash
#
# gemma3-27b_lora.sh -- Gemma-3-27b-it with tobrun's reasoning LoRA (r=16, LM q/k/v + SigLIP vision tower)
# =============================================================================
#
# Knobs: scripts/lora_common.sh. Requests pick the adapter with "lora_path".
#
# The SigLIP tower takes LoRA too (per request, on image inputs); this
# adapter's vision lora_B tensors are all zero, so only its LM part acts.
#
# Usage:
#   ./scripts/gemma3-27b_lora.sh
#   CUDA_DEVICES=7 HOST_PORT=18778 ./scripts/gemma3-27b_lora.sh

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lora_common.sh
source "$SCRIPT_DIR/lora_common.sh"

MODEL_PATH="${MODEL_PATH:-/models/google/gemma-3-27b-it}"
LORA_MODULES="${LORA_MODULES:-reasoning=/models/LORA/tobrun/gemma3-27b-LoRA-reasoning}"

lora_serve gemma3-27b_lora
