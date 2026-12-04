#!/usr/bin/env bash
#
# qwen2.5-1.5b_lora.sh -- Qwen2.5-1.5B-Instruct with its code LoRA adapter
# =============================================================================
#
# Adapter: bharati2324/Qwen2.5-1.5B-Instruct-Code-LoRA-r16v3 (r=16, alpha=32,
# q/k/v/o/gate/up/down), served as "code". Knobs: scripts/lora_common.sh.
#
# Usage:
#   ./scripts/qwen2.5-1.5b_lora.sh
#   CUDA_DEVICES=7 HOST_PORT=18778 ./scripts/qwen2.5-1.5b_lora.sh
#
# Probe:
#   curl -sS http://127.0.0.1:8778/v1/completions -H 'Content-Type: application/json' \
#     -d '{"model":"test","prompt":"def fib(n):","max_tokens":32,"temperature":0,"lora_path":"code"}'

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lora_common.sh
source "$SCRIPT_DIR/lora_common.sh"

MODEL_PATH="${MODEL_PATH:-/models/Qwen/Qwen2.5-1.5B-Instruct}"
LORA_MODULES="${LORA_MODULES:-code=/models/LORA/bharati2324/Qwen2.5-1.5B-Instruct-Code-LoRA-r16v3}"
lora_serve qwen2.5-1.5b_lora
