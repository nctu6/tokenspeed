#!/usr/bin/env bash
#
# deepSeek-V4.1-flash-1017-rft1.sh -- serve DeepSeek-V4.1-Flash-1017-rft1 on AMD MI350 (TP=4)
# =============================================================================
#
# Serves /workspace/models/unieai/DeepSeek-V4.1-Flash-1017-rft1 on 4 AMD GPUs
# (default GPUs 4,5,6,7) with sharded Engram host tables and DSPARK speculative
# decoding. Uses <repo>/.venv by default when present (or system Python when
# running inside the ROCm Docker image).
#
# Env vars (defaults in parentheses):
#   MODEL_PATH                 (/workspace/models/unieai/DeepSeek-V4.1-Flash-1017-rft1)
#   SERVED_MODEL_NAME          (DeepSeek-V4.1-Flash-1017-rft1) SPACE-separated for several names.
#   HOST_PORT                  (8978) exits if already in use.
#   HIP_DEVICES                (4,5,6,7) exported as HIP_VISIBLE_DEVICES.
#   TENSOR_PARALLEL_SIZE       (4) must match the HIP_DEVICES count.
#   DTYPE                      (bfloat16)
#   MAX_MODEL_LEN              (32768)
#   MAX_TOTAL_TOKENS           (262144)
#   MAX_NUM_SEQS               (32)
#   CHUNKED_PREFILL_SIZE       (8192)
#   MAX_CUDAGRAPH_CAPTURE_SIZE (32)
#   ENABLE_KVSTORE             (0) 0 passes --disable-kvstore.
#   DISABLE_PREFILL_GRAPH      (1) 1 passes --disable-prefill-graph.
#   ENABLE_DSPARK              (1) 1 passes --speculative-algorithm DSPARK.
#   ENGRAM_HOST_TABLE          (1) 1 passes --engram-host-table.
#   ENGRAM_HOST_TABLE_LAYOUT   (sharded)
#   LANGUAGE_MODEL_ONLY        (1) 1 passes --language-model-only.
#   REASONING_PARSER           (deepseek_v41)
#   TOOL_CALL_PARSER           (deepseek_v41)
#   GPU_MEMORY_UTILIZATION     (empty; engine default)
#   VENV_DIR                   (<repo>/.venv)
#   TMPDIR                     (<repo>/tmp)
#   EXTRA_SERVE_ARGS           (empty) appended verbatim to `tokenspeed serve`.
#   TOKENSPEED_V41_RESIDUAL_ABLATION (unset) optional refit ablation table (.safetensors
#                              with directions [L, hidden] + alpha [L]); applied at load.
#                              Passed through; exits if set to a missing file.
#   TOKENSPEED_V41_RESIDUAL_PROJECT (unset) optional runtime residual projection /
#                              conditional steering table (.safetensors with directions,
#                              alpha, optional steer/cond/gate_proj). Passed through;
#                              exits if set to a missing file.
#   TOKENSPEED_V41_ACT_DUMP    (unset) optional dir for per-prefill residual dumps
#                              (research; single request at a time). Passed through.
#
# Usage:
#   ./scripts/deepSeek-V4.1-flash-1017-rft1.sh
#   HOST_PORT=8979 HIP_DEVICES=4,5,6,7 ./scripts/deepSeek-V4.1-flash-1017-rft1.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"

MODEL_PATH="${MODEL_PATH:-/workspace/models/unieai/DeepSeek-V4.1-Flash-1017-rft1}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1017-rft1}"
HOST_PORT="${HOST_PORT:-8978}"
HIP_DEVICES="${HIP_DEVICES:-4,5,6,7}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-8192}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-32}"
ENABLE_KVSTORE="${ENABLE_KVSTORE:-0}"
DISABLE_PREFILL_GRAPH="${DISABLE_PREFILL_GRAPH:-1}"
ENABLE_DSPARK="${ENABLE_DSPARK:-1}"
ENGRAM_HOST_TABLE="${ENGRAM_HOST_TABLE:-1}"
ENGRAM_HOST_TABLE_LAYOUT="${ENGRAM_HOST_TABLE_LAYOUT:-sharded}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-1}"
REASONING_PARSER="${REASONING_PARSER:-deepseek_v41}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-deepseek_v41}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"

export TMPDIR="${TMPDIR:-$REPO_ROOT/tmp}"
mkdir -p "$TMPDIR"

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "ERROR: MODEL_PATH does not exist: $MODEL_PATH" >&2
    exit 1
fi

if (exec 3<>"/dev/tcp/127.0.0.1/${HOST_PORT}") 2>/dev/null; then
    echo "ERROR: port ${HOST_PORT} is already in use; set HOST_PORT." >&2
    exit 1
fi

ndev="$(awk -F',' '{print NF}' <<<"$HIP_DEVICES")"
if [[ "$ndev" -ne "$TENSOR_PARALLEL_SIZE" ]]; then
    echo "ERROR: HIP_DEVICES=$HIP_DEVICES has $ndev GPUs, TENSOR_PARALLEL_SIZE=$TENSOR_PARALLEL_SIZE" >&2
    exit 1
fi

if [[ -f "$VENV_DIR/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
elif ! command -v tokenspeed >/dev/null 2>&1; then
    echo "ERROR: no venv at $VENV_DIR and 'tokenspeed' is not on PATH." >&2
    exit 1
fi

export HIP_VISIBLE_DEVICES="$HIP_DEVICES"

# Optional refit research hooks: passed through only when set by the caller
# (never enabled by default). Empty values are treated as unset.
if [[ -n "${TOKENSPEED_V41_RESIDUAL_ABLATION:-}" ]]; then
    if [[ ! -f "$TOKENSPEED_V41_RESIDUAL_ABLATION" ]]; then
        echo "ERROR: TOKENSPEED_V41_RESIDUAL_ABLATION=$TOKENSPEED_V41_RESIDUAL_ABLATION is not an existing file." >&2
        exit 1
    fi
    export TOKENSPEED_V41_RESIDUAL_ABLATION
    v41_ablation_status="ON ($TOKENSPEED_V41_RESIDUAL_ABLATION)"
else
    unset TOKENSPEED_V41_RESIDUAL_ABLATION
    v41_ablation_status="off"
fi
if [[ -n "${TOKENSPEED_V41_RESIDUAL_PROJECT:-}" ]]; then
    if [[ ! -f "$TOKENSPEED_V41_RESIDUAL_PROJECT" ]]; then
        echo "ERROR: TOKENSPEED_V41_RESIDUAL_PROJECT=$TOKENSPEED_V41_RESIDUAL_PROJECT is not an existing file." >&2
        exit 1
    fi
    export TOKENSPEED_V41_RESIDUAL_PROJECT
    v41_project_status="ON ($TOKENSPEED_V41_RESIDUAL_PROJECT)"
else
    unset TOKENSPEED_V41_RESIDUAL_PROJECT || true
    v41_project_status="off"
fi
if [[ -n "${TOKENSPEED_V41_ACT_DUMP:-}" ]]; then
    export TOKENSPEED_V41_ACT_DUMP
    v41_act_dump_status="ON ($TOKENSPEED_V41_ACT_DUMP)"
else
    unset TOKENSPEED_V41_ACT_DUMP
    v41_act_dump_status="off"
fi
export HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-}"

# --served-model-name is nargs="+": SPACE-separated names, each its own argv item.
# shellcheck disable=SC2206
_served_names=($SERVED_MODEL_NAME)
cmd=(
    tokenspeed serve "$MODEL_PATH"
    --served-model-name "${_served_names[@]}"
    --host 0.0.0.0
    --port "$HOST_PORT"
    --trust-remote-code
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
    --dtype "$DTYPE"
    --max-model-len "$MAX_MODEL_LEN"
    --max-total-tokens "$MAX_TOTAL_TOKENS"
    --max-num-seqs "$MAX_NUM_SEQS"
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
    --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE"
)
if [[ "$ENABLE_KVSTORE" == "0" ]]; then
    cmd+=(--disable-kvstore)
fi
if [[ "$DISABLE_PREFILL_GRAPH" == "1" ]]; then
    cmd+=(--disable-prefill-graph)
fi
if [[ "$ENABLE_DSPARK" == "1" ]]; then
    cmd+=(--speculative-algorithm DSPARK)
fi
if [[ -n "$ENGRAM_HOST_TABLE" && "$ENGRAM_HOST_TABLE" != "0" ]]; then
    cmd+=(--engram-host-table --engram-host-table-layout "$ENGRAM_HOST_TABLE_LAYOUT")
fi
if [[ -n "$LANGUAGE_MODEL_ONLY" && "$LANGUAGE_MODEL_ONLY" != "0" ]]; then
    cmd+=(--language-model-only)
fi
if [[ -n "$GPU_MEMORY_UTILIZATION" ]]; then
    cmd+=(--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
fi
if [[ -n "$REASONING_PARSER" ]]; then
    cmd+=(--reasoning-parser "$REASONING_PARSER")
fi
if [[ -n "$TOOL_CALL_PARSER" ]]; then
    cmd+=(--tool-call-parser "$TOOL_CALL_PARSER")
fi
if [[ -n "${EXTRA_SERVE_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    _extra=($EXTRA_SERVE_ARGS)
    cmd+=("${_extra[@]}")
fi

echo "[deepSeek-V4.1-flash-1017-rft1] HIP_DEVICES=${HIP_DEVICES} TP=${TENSOR_PARALLEL_SIZE} dspark=${ENABLE_DSPARK} kvstore=${ENABLE_KVSTORE} engram_host_table=${ENGRAM_HOST_TABLE} (${ENGRAM_HOST_TABLE_LAYOUT}) lm_only=${LANGUAGE_MODEL_ONLY} port=${HOST_PORT} TMPDIR=${TMPDIR} model=${MODEL_PATH}" >&2
echo "[deepSeek-V4.1-flash-1017-rft1] TOKENSPEED_V41_RESIDUAL_PROJECT=${v41_project_status} TOKENSPEED_V41_RESIDUAL_ABLATION=${v41_ablation_status} TOKENSPEED_V41_ACT_DUMP=${v41_act_dump_status}" >&2
exec "${cmd[@]}"
