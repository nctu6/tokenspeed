#!/usr/bin/env bash
#
# muse-glimmer-30b.sh -- Muse-Glimmer-30B (dense, BF16) on one GPU
# =============================================================================
#
# TP1 by default: ~56 GB of weights on a 96 GB GPU. Text only for now: the
# perception encoder is not ported yet, so the model is served as text-only
# (its vision tensors are skipped at load).
#
# Knobs (env):
#   MODEL_PATH           default: /models/meta-models/Muse-Glimmer-30B
#   CUDA_DEVICES         default: 6
#   TENSOR_PARALLEL_SIZE default: 1 (must match the device count)
#   HOST_PORT            default: 8778 (exits if in use)
#   SERVED_MODEL_NAME    default: test
#   MAX_NUM_SEQS         default: 64
#   MAX_MODEL_LEN        default: 32768
#   GPU_MEMORY_UTILIZATION  default: empty (engine default)
#   EXTRA_SERVE_ARGS     appended verbatim to `tokenspeed serve`
#   VENV_DIR             default: <repo>/.venv
#
# Usage:
#   ./scripts/muse-glimmer-30b.sh
#   CUDA_DEVICES=7 HOST_PORT=18778 ./scripts/muse-glimmer-30b.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"

MODEL_PATH="${MODEL_PATH:-/models/meta-models/Muse-Glimmer-30B}"
CUDA_DEVICES="${CUDA_DEVICES:-6}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
HOST_PORT="${HOST_PORT:-8778}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-test}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"

if (exec 3<>"/dev/tcp/127.0.0.1/${HOST_PORT}") 2>/dev/null; then
    echo "ERROR: port ${HOST_PORT} is already in use; set HOST_PORT." >&2
    exit 1
fi
ndev="$(awk -F',' '{print NF}' <<<"$CUDA_DEVICES")"
if [[ "$ndev" -ne "$TENSOR_PARALLEL_SIZE" ]]; then
    echo "ERROR: CUDA_DEVICES=$CUDA_DEVICES has $ndev GPUs, TENSOR_PARALLEL_SIZE=$TENSOR_PARALLEL_SIZE" >&2
    exit 1
fi
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    echo "ERROR: venv not found at $VENV_DIR. Run ./scripts/install.sh first (or set VENV_DIR)." >&2
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export FLASHINFER_DISABLE_VERSION_CHECK=1

cmd=(
    tokenspeed serve "$MODEL_PATH"
    --served-model-name "$SERVED_MODEL_NAME"
    --host 0.0.0.0
    --port "$HOST_PORT"
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
    --dtype bfloat16
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-model-len "$MAX_MODEL_LEN"
)
[[ -n "$GPU_MEMORY_UTILIZATION" ]] && cmd+=(--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
if [[ -n "${EXTRA_SERVE_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    extra=($EXTRA_SERVE_ARGS)
    cmd+=("${extra[@]}")
fi
echo "[muse-glimmer-30b] CUDA_DEVICES=$CUDA_DEVICES TP=$TENSOR_PARALLEL_SIZE MAX_MODEL_LEN=$MAX_MODEL_LEN MAX_NUM_SEQS=$MAX_NUM_SEQS model=$MODEL_PATH" >&2
exec "${cmd[@]}"
