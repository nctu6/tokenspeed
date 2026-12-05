#!/usr/bin/env bash
#
# qwen4-35b-a3b_lora.sh -- Qwen4-35B-A3B with the uncensored LoRA (OpenUncensored, r=2, GDN out_proj + o_proj + shared and routed expert down_proj)
# =============================================================================
#
# Knobs: scripts/lora_common.sh. Requests pick the adapter with "lora_path".
#
# Usage:
#   ./scripts/qwen4-35b-a3b_lora.sh
#   CUDA_DEVICES=7 HOST_PORT=18778 ./scripts/qwen4-35b-a3b_lora.sh

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lora_common.sh
source "$SCRIPT_DIR/lora_common.sh"

MODEL_PATH="${MODEL_PATH:-/models/Qwen/Qwen4-35B-A3B}"
LORA_MODULES="${LORA_MODULES:-uncensored=/models/LORA/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA}"
# Routed-expert LoRA runs on the Triton BF16 experts. The checkpoint ships
# its tokenizer as custom code (tokenization_qwen4.py) and, for Jinja chat
# templates such as the gateway applies, the same vocabulary with a template
# in tokenizer-compat/.
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:---moe-backend triton --trust-remote-code --tokenizer $MODEL_PATH/tokenizer-compat}"

lora_serve qwen4-35b-a3b_lora
