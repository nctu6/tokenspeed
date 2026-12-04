#!/usr/bin/env bash
#
# deepseek-v4.1-flash-1017_lora.sh -- DeepSeek-V4.1-Flash-1017 with the uncensored LoRA
# (PhalaCloud, r=45: attn.wq_a / wq_b / wkv / wo_b and the shared-expert down_proj)
# =============================================================================
#
# Runs scripts/deepseek-v4.1-flash-1017.sh (all its knobs apply) with the
# adapter loaded; requests pick it with "lora_path". On two 96 GB GPUs that
# script keeps the first 128 of the 384 routed experts (ROUTED_EXPERTS) and
# the Engram tables in host memory, so the base model itself is a pruned one.
#
# LoRA-specific defaults:
#   ENABLE_DSPARK=0      speculative decoding with LoRA is not verified
#   MOE_BACKEND=marlin   MegaMoE fuses the shared expert, whose down_proj the
#                        adapter targets (the LoRA manager refuses that)
#   ENABLE_PREFIX_CACHING=0  pages are not keyed by adapter yet
#   LORA_MODULES         default: uncensored=/models/LORA/PhalaCloud/DeepSeek-V4.1-Flash-1017-Uncensored-LoRA
#
# Usage:
#   CUDA_DEVICES=6,7 ./scripts/deepseek-v4.1-flash-1017_lora.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
LORA_MODULES="${LORA_MODULES:-uncensored=/models/LORA/PhalaCloud/DeepSeek-V4.1-Flash-1017-Uncensored-LoRA}"
export ENABLE_DSPARK="${ENABLE_DSPARK:-0}"
export MOE_BACKEND="${MOE_BACKEND:-marlin}"
export ENABLE_PREFIX_CACHING=0
export EXTRA_SERVE_ARGS="--enable-lora --lora-modules ${LORA_MODULES} ${EXTRA_SERVE_ARGS:-}"
exec "$SCRIPT_DIR/deepseek-v4.1-flash-1017.sh" "$@"
