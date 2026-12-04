#!/usr/bin/env bash
#
# lora_common.sh -- shared launcher for the scripts/*_lora.sh wrappers
# =============================================================================
#
# Sourced, not run. A wrapper sets MODEL_PATH and LORA_MODULES (and any
# defaults below), then calls `lora_serve <tag>`.
#
# Knobs (env; a wrapper may preset them, the caller's env always wins):
#   MODEL_PATH           base model directory (required)
#   LORA_MODULES         space-separated NAME=PATH adapters (required); a
#                        request picks one with "lora_path": "NAME"
#   MAX_LORAS            GPU adapter slots (default: number of adapters)
#   MAX_LORA_RANK        largest slot rank (default: largest adapter rank)
#   SERVED_MODEL_NAME    default: test
#   HOST_PORT            default: 8778 (exits if in use)
#   CUDA_DEVICES         default: 6
#   TENSOR_PARALLEL_SIZE default: 1 (must match the device count)
#   MAX_NUM_SEQS         default: 32
#   MAX_MODEL_LEN        default: 8192
#   DTYPE                default: bfloat16
#   KV_CACHE_DTYPE       default: empty (engine default)
#   GPU_MEMORY_UTILIZATION  default: empty (engine default)
#   ENFORCE_EAGER        non-empty = --enforce-eager (no CUDA graphs)
#   EXTRA_SERVE_ARGS     appended verbatim to `tokenspeed serve`
#   ENABLE_KVSTORE       default: 0 (--disable-kvstore). 1 keeps the Host KVStore
#                        (L2) behind the prefix cache on
#   VENV_DIR             default: <repo>/.venv
#
# Prefix caching stays on: the engine hashes a LoRA request's prompt under its
# adapter's namespace (a digest of the adapter files), so requests reuse only
# KV computed with the same adapter, and base-model requests only base KV.
#
# Probe (after the server is up):
#   curl -sS http://127.0.0.1:${HOST_PORT}/v1/completions \
#     -H 'Content-Type: application/json' \
#     -d '{"model":"test","prompt":"def fib(n):","max_tokens":32,"temperature":0,"lora_path":"NAME"}'
# Omit "lora_path" for the base model.

lora_serve() {
    local tag="$1"
    : "${MODEL_PATH:?MODEL_PATH is required}"
    : "${LORA_MODULES:?LORA_MODULES (NAME=PATH ...) is required}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-test}"
    HOST_PORT="${HOST_PORT:-8778}"
    CUDA_DEVICES="${CUDA_DEVICES:-6}"
    TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
    DTYPE="${DTYPE:-bfloat16}"
    KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-}"
    VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"

    if (exec 3<>"/dev/tcp/127.0.0.1/${HOST_PORT}") 2>/dev/null; then
        echo "ERROR: port ${HOST_PORT} is already in use; set HOST_PORT." >&2
        exit 1
    fi
    local ndev
    ndev="$(awk -F',' '{print NF}' <<<"$CUDA_DEVICES")"
    if [[ "$ndev" -ne "$TENSOR_PARALLEL_SIZE" ]]; then
        echo "ERROR: CUDA_DEVICES=$CUDA_DEVICES has $ndev GPUs, TENSOR_PARALLEL_SIZE=$TENSOR_PARALLEL_SIZE" >&2
        exit 1
    fi
    local module path
    for module in $LORA_MODULES; do
        path="${module#*=}"
        if [[ "$module" != *=* || ! -f "$path/adapter_config.json" ]]; then
            echo "ERROR: LoRA module '$module' is not NAME=PATH with $path/adapter_config.json" >&2
            exit 1
        fi
    done
    if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
        echo "ERROR: venv not found at $VENV_DIR. Run ./scripts/install.sh first (or set VENV_DIR)." >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
    export FLASHINFER_DISABLE_VERSION_CHECK=1

    # shellcheck disable=SC2206
    local modules=($LORA_MODULES)
    local cmd=(
        tokenspeed serve "$MODEL_PATH"
        --served-model-name "$SERVED_MODEL_NAME"
        --host 0.0.0.0
        --port "$HOST_PORT"
        --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
        --dtype "$DTYPE"
        --max-num-seqs "$MAX_NUM_SEQS"
        --max-model-len "$MAX_MODEL_LEN"
        --enable-lora
        --lora-modules "${modules[@]}"
    )
    [[ "${ENABLE_KVSTORE:-0}" == "1" ]] || cmd+=(--disable-kvstore)
    [[ -n "${MAX_LORAS:-}" ]] && cmd+=(--max-loras "$MAX_LORAS")
    [[ -n "${MAX_LORA_RANK:-}" ]] && cmd+=(--max-lora-rank "$MAX_LORA_RANK")
    [[ -n "$KV_CACHE_DTYPE" ]] && cmd+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
    [[ -n "$GPU_MEMORY_UTILIZATION" ]] && cmd+=(--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
    [[ -n "${ENFORCE_EAGER:-}" ]] && cmd+=(--enforce-eager)
    if [[ -n "${EXTRA_SERVE_ARGS:-}" ]]; then
        # shellcheck disable=SC2206
        local extra=($EXTRA_SERVE_ARGS)
        cmd+=("${extra[@]}")
    fi
    echo "[$tag] CUDA_DEVICES=$CUDA_DEVICES TP=$TENSOR_PARALLEL_SIZE model=$MODEL_PATH lora=${LORA_MODULES}" >&2
    exec "${cmd[@]}"
}
