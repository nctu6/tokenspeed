#!/usr/bin/env bash
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Serve Qwen3.8-27B (dense, GDN hybrid, BF16) with EAGLE-4 speculative decoding.
#
# Env (all optional):
#   MODEL_PATH           default: /models/Qwen/Qwen3.8-27B
#   DRAFT_MODEL_PATH     default: /models/EAGLE-Corp/Qwen3.8-27B-EAGLE4 (an
#                        EAGLE-4 draft: LlamaForCausalLMEagle4 in its config)
#   SERVED_MODEL_NAME    default: test
#   HOST_PORT            default: 8778 (the script exits if it is in use)
#   CUDA_DEVICES         default: 6
#   TENSOR_PARALLEL_SIZE default: 1 (BF16 weights are about 52 GiB)
#   MAX_NUM_SEQS         default: 32 (EAGLE-4 draft trees run at most 32 requests)
#   MAX_MODEL_LEN        default: 32768
#   GPU_MEMORY_UTILIZATION  default: 0.9
#   KV_CACHE_DTYPE       default: auto (bf16). Unset/empty = omit the flag. GSM8K-
#                        style accuracy (400 items x 2) on one SM120 GPU: no
#                        speculation fp8 0.808 / bf16 0.821, EAGLE-4 chain fp8
#                        0.797 / bf16 0.831, so fp8 costs this model accuracy.
#                        The draft tree path also needs bf16 (mha tree cascade).
#   ATTENTION_BACKEND    default: mha on the draft tree path (see below),
#                        else empty (engine auto).
#   REASONING_PARSER     default: qwen3 (empty = omit)
#   SPECULATIVE          default: eagle4 when DRAFT_MODEL_PATH holds an EAGLE-4
#                        draft, else mtp when the checkpoint ships an MTP layer,
#                        else off. eagle4 / mtp / dflash / suffix / off force one
#                        (eagle4 and mtp fail when their weights are missing;
#                        suffix needs no draft weights). Any
#                        --speculative-* flag in EXTRA_SERVE_ARGS replaces it.
#   EAGLE4_DATA_PATH     default: empty. An EAGLE-Harness run directory measured
#                        for this setup (see "EAGLE-Harness" below): set, the
#                        draft runs EAGLE-Harness rounds (exec mode 0) sized from
#                        its cost data; empty, a static draft.
#   EAGLE4_TOPK / EAGLE4_NUM_STEPS / EAGLE4_NUM_DRAFT_TOKENS
#                        default: 1 / 7 / 8 (a chain of 7 draft tokens).
#                        EAGLE4_TOPK > 1 drafts a tree of that many children per
#                        node, EAGLE4_NUM_STEPS levels and EAGLE4_NUM_DRAFT_TOKENS
#                        verified nodes. EAGLE-Harness cost data fixes the shape
#                        it was measured with (see "EAGLE-Harness" below).
#   EAGLE4_INTENSITY     default: high_intensity for trees (topk > 1),
#                        chain_intensity for chains; EAGLE-Harness only.
#   EAGLE4_CHAIN_WIDTH_TABLE  default: empty (engine: off); EAGLE-Harness chains.
#   MTP_NUM_STEPS        default: 3 (SPECULATIVE=mtp)
#   SUFFIX_NUM_DRAFT_TOKENS  default: 8 (SPECULATIVE=suffix; drafts per round)
#   DFLASH_MODEL_PATH    default: /models/z-lab/Qwen3.8-27B-DFlash2 (SPECULATIVE=
#                        dflash; a DFlash/DFlash2 draft, whose block_size fixes
#                        the verify width: steps = block_size - 1)
#   MAX_CUDAGRAPH_CAPTURE_SIZE  default: 128 when MAX_NUM_SEQS > 128, else empty
#                        (engine ladder up to MAX_NUM_SEQS). Set but empty =
#                        engine default.
#   EXTRA_SERVE_ARGS     default: empty; appended verbatim to `tokenspeed serve`.
#   VENV_DIR             default: ./.venv
#
# EAGLE-Harness: the dynamic rounds read cost data measured on the serving
# setup (GPU, TP size, draft shape, attention backend mha, state dtype). Measure
# once, then serve the same shape with EAGLE4_DATA_PATH set to the run directory.
# Trees (at most 32 requests):
#   python -m tokenspeed.runtime.execution.drafter.eagle_harness.measure_run \
#     --model /models/Qwen/Qwen3.8-27B \
#     --draft-model /models/EAGLE-Corp/Qwen3.8-27B-EAGLE4 --run-dir <dir> \
#     --tp-size 1 --attention-backend mha --compute-intensity high_intensity \
#     --topk 4 --num-steps 12 --num-draft-tokens 16 --max-bs 32 \
#     --mamba-ssm-dtype float32
#   EAGLE4_TOPK=4 EAGLE4_NUM_STEPS=12 EAGLE4_NUM_DRAFT_TOKENS=16 \
#     EAGLE4_DATA_PATH=<dir> ./scripts/qwen3.8-27b.sh
# Chains: --compute-intensity chain_intensity --topk 1 --num-steps 15
#   --num-draft-tokens 16 (serving needs every chain width up to 16), then
#   EAGLE4_NUM_STEPS=15 EAGLE4_NUM_DRAFT_TOKENS=16 EAGLE4_DATA_PATH=<dir>.
# On one SM120 GPU the tree run's bs_32 table fails the policy's model cost
# ratio bound (103 > 100: the draft is too cheap next to a 32-request target
# step) and the chain run ran out of memory at --max-bs 64. Each batch reads its
# nearest measured table, so a run directory without those tables serves.
#
# Measured on one SM120 GPU (RTX PRO 6000), BF16 weights, MAX_NUM_SEQS=32,
# MAX_MODEL_LEN=32768, GPU_MEMORY_UTILIZATION=0.9. RAG out tok/s (about 3.3k
# prompt tokens, 256 output tokens, greedy), C=1/8/16/32:
#   no speculation, bf16 KV           28.0/194.2/335.2/517.1
#   MTP 3, bf16 KV                    68.7/384.1/604.2/839.9
#   DFlash2 (block 8), bf16 KV        83.2/435.8/642.5/839.3
#   EAGLE-4 static chain 7, bf16 KV   87.1/449.6/658.0/865.2   (default)
#   EAGLE-4 static tree 4x4/16        91.1/443.5/630.8/746.0
#   EAGLE-4 harness tree 4x12/16      105.1/477.6/672.2/793.1  (EAGLE4_DATA_PATH)
#   EAGLE-4 harness chain 15/16       90.6/420.5/602.2/728.2
#   vLLM 0.34: off 26.5/187.1/323.5/516.3, MTP 3 65.2/390.7/613.7/848.4,
#              DFlash2 78.5/425.8/612.7/633.2 (no EAGLE-4 in vLLM 0.34).
# Accuracy (GSM8K-style, 400 items x 2): off 0.821, EAGLE-4 chain 0.831,
# EAGLE-4 harness tree 0.830, DFlash2 0.828 (bf16 KV); with fp8 KV off 0.808,
# EAGLE-4 chain 0.797, MTP 0.805, DFlash2 0.796.
#
# Usage:
#   ./scripts/qwen3.8-27b.sh
#   CUDA_DEVICES=7 HOST_PORT=18778 ./scripts/qwen3.8-27b.sh
#   SPECULATIVE=mtp ./scripts/qwen3.8-27b.sh
#   EAGLE4_DATA_PATH=/path/to/run-dir ./scripts/qwen3.8-27b.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"

# DFlash block size (the verify width) from the draft config, empty when absent.
_dflash_block_size() {
    python3 - "$1" <<'PY'
import json
import os
import sys
path = os.path.join(sys.argv[1], "config.json")
if os.path.isfile(path):
    with open(path) as f:
        size = (json.load(f).get("dflash_config") or {}).get("block_size")
    if size:
        print(int(size))
PY
}

# MTP layer: config.json declares mtp_num_hidden_layers >= 1 (top level or
# text_config) and the weight index (or the safetensors headers when there is
# no index) holds mtp.* tensors.
_checkpoint_has_mtp() {
    python3 - "$1" <<'PY'
import glob
import json
import os
import struct
import sys
root = sys.argv[1]
config_path = os.path.join(root, "config.json")
if not os.path.isfile(config_path):
    sys.exit(1)
with open(config_path) as f:
    config = json.load(f)
layers = max(int(c.get("mtp_num_hidden_layers") or 0) for c in (config, config.get("text_config") or {}))
if layers < 1:
    sys.exit(1)
index_path = os.path.join(root, "model.safetensors.index.json")
if os.path.isfile(index_path):
    with open(index_path) as f:
        names = list(json.load(f)["weight_map"])
else:
    names = []
    for path in glob.glob(os.path.join(root, "*.safetensors")):
        with open(path, "rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            names += json.loads(f.read(header_len))
sys.exit(0 if any(n.startswith("mtp.") for n in names) else 1)
PY
}

# EAGLE-4 draft: config.json names the EAGLE-4 draft architecture and a
# safetensors file sits beside it.
_is_eagle4_draft() {
    python3 - "$1" <<'PY'
import glob
import json
import os
import sys
root = sys.argv[1]
config_path = os.path.join(root, "config.json")
if not os.path.isfile(config_path):
    sys.exit(1)
with open(config_path) as f:
    config = json.load(f)
ok = "LlamaForCausalLMEagle4" in (config.get("architectures") or [])
sys.exit(0 if ok and glob.glob(os.path.join(root, "*.safetensors")) else 1)
PY
}

MODEL_PATH="${MODEL_PATH:-/models/Qwen/Qwen3.8-27B}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-/models/EAGLE-Corp/Qwen3.8-27B-EAGLE4}"
DFLASH_MODEL_PATH="${DFLASH_MODEL_PATH:-/models/z-lab/Qwen3.8-27B-DFlash2}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-test}"
HOST_PORT="${HOST_PORT:-8778}"
if (exec 3<>"/dev/tcp/127.0.0.1/${HOST_PORT}") 2>/dev/null; then
    echo "ERROR: port ${HOST_PORT} is already in use. Set HOST_PORT to a free port, e.g. HOST_PORT=18778 $0" >&2
    exit 1
fi
CUDA_DEVICES="${CUDA_DEVICES:-6}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"
DTYPE="${DTYPE:-bfloat16}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"

_NDEV="$(awk -F',' '{print NF}' <<<"$CUDA_DEVICES")"
if [[ "${_NDEV}" -ne "${TENSOR_PARALLEL_SIZE}" ]]; then
    echo "ERROR: CUDA_DEVICES='$CUDA_DEVICES' has ${_NDEV} device(s) but TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE}." >&2
    exit 1
fi

# --- speculative decoding --------------------------------------------------
SPECULATIVE="${SPECULATIVE:-auto}"
_spec=off
if [[ "${EXTRA_SERVE_ARGS:-}" == *--speculative* ]]; then
    if [[ "$SPECULATIVE" != auto ]]; then
        echo "ERROR: SPECULATIVE=$SPECULATIVE conflicts with --speculative-* in EXTRA_SERVE_ARGS; set only one." >&2
        exit 1
    fi
else
    case "$SPECULATIVE" in
        auto)
            if _is_eagle4_draft "$DRAFT_MODEL_PATH"; then
                _spec=eagle4
            elif _checkpoint_has_mtp "$MODEL_PATH"; then
                _spec=mtp
            fi
            ;;
        eagle4)
            if ! _is_eagle4_draft "$DRAFT_MODEL_PATH"; then
                echo "ERROR: SPECULATIVE=eagle4 but $DRAFT_MODEL_PATH is not an EAGLE-4 draft (LlamaForCausalLMEagle4 config + safetensors)." >&2
                exit 1
            fi
            _spec=eagle4
            ;;
        mtp)
            if ! _checkpoint_has_mtp "$MODEL_PATH"; then
                echo "ERROR: SPECULATIVE=mtp but $MODEL_PATH has no MTP layer (mtp_num_hidden_layers / mtp.* weights)." >&2
                exit 1
            fi
            _spec=mtp
            ;;
        dflash)
            if [[ -z "$(_dflash_block_size "$DFLASH_MODEL_PATH")" ]]; then
                echo "ERROR: SPECULATIVE=dflash but $DFLASH_MODEL_PATH has no dflash_config.block_size." >&2
                exit 1
            fi
            _spec=dflash
            ;;
        suffix) _spec=suffix ;;
        off) ;;
        *)
            echo "ERROR: SPECULATIVE must be auto, eagle4, mtp, dflash, suffix or off (got '$SPECULATIVE')." >&2
            exit 1
            ;;
    esac
fi

EAGLE4_DATA_PATH="${EAGLE4_DATA_PATH:-}"
EAGLE4_TOPK="${EAGLE4_TOPK:-1}"
EAGLE4_NUM_STEPS="${EAGLE4_NUM_STEPS:-7}"
EAGLE4_NUM_DRAFT_TOKENS="${EAGLE4_NUM_DRAFT_TOKENS:-8}"
# Draft trees and every EAGLE-Harness round (chains included) run on the draft
# tree path, which verifies through the mha backend's tree cascade (over the
# bf16 cache); static chains keep the engine's attention choice.
_tree_path=0
if [[ "$_spec" == eagle4 && ( "$EAGLE4_TOPK" -gt 1 || -n "$EAGLE4_DATA_PATH" ) ]]; then
    _tree_path=1
fi
if [[ "$_tree_path" -eq 1 ]]; then
    ATTENTION_BACKEND="${ATTENTION_BACKEND-mha}"
else
    ATTENTION_BACKEND="${ATTENTION_BACKEND-}"
fi
KV_CACHE_DTYPE="${KV_CACHE_DTYPE-auto}"

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export FLASHINFER_DISABLE_VERSION_CHECK=1

if [[ ! -x "$VENV_DIR/bin/tokenspeed" && ! -f "$VENV_DIR/bin/activate" ]]; then
    echo "ERROR: venv not found at $VENV_DIR. Run ./scripts/install.sh first (or set VENV_DIR)." >&2
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

cmd=(
    tokenspeed serve "$MODEL_PATH"
    --served-model-name "$SERVED_MODEL_NAME"
    --host 0.0.0.0
    --port "$HOST_PORT"
    --trust-remote-code
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
    --dtype "$DTYPE"
    --max-num-seqs "$MAX_NUM_SEQS"
    --enable-prefix-caching
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
)
if [[ -n "$REASONING_PARSER" ]]; then
    cmd+=(--reasoning-parser "$REASONING_PARSER")
fi
if [[ -n "$KV_CACHE_DTYPE" ]]; then
    cmd+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
fi
if [[ -n "$ATTENTION_BACKEND" ]]; then
    cmd+=(--attention-backend "$ATTENTION_BACKEND")
fi

case "$_spec" in
    eagle4)
        cmd+=(--speculative-algorithm EAGLE4 --speculative-draft-model-path "$DRAFT_MODEL_PATH"
            --speculative-eagle-topk "$EAGLE4_TOPK" --speculative-num-steps "$EAGLE4_NUM_STEPS"
            --speculative-num-draft-tokens "$EAGLE4_NUM_DRAFT_TOKENS")
        if [[ -n "$EAGLE4_DATA_PATH" ]]; then
            if [[ "$EAGLE4_TOPK" -gt 1 ]]; then
                EAGLE4_INTENSITY="${EAGLE4_INTENSITY:-high_intensity}"
            else
                EAGLE4_INTENSITY="${EAGLE4_INTENSITY:-chain_intensity}"
            fi
            cmd+=(--speculative-exec-mode 0 --speculative-data-path "$EAGLE4_DATA_PATH"
                --speculative-compute-intensity "$EAGLE4_INTENSITY")
            if [[ -n "${EAGLE4_CHAIN_WIDTH_TABLE:-}" ]]; then
                cmd+=(--speculative-chain-width-table "$EAGLE4_CHAIN_WIDTH_TABLE")
            fi
        fi
        echo "[qwen3.8-27b] EAGLE-4 (topk=${EAGLE4_TOPK} steps=${EAGLE4_NUM_STEPS} draft_tokens=${EAGLE4_NUM_DRAFT_TOKENS} harness=${EAGLE4_DATA_PATH:-off}; SPECULATIVE=off turns it off)" >&2
        ;;
    dflash)
        _block="$(_dflash_block_size "$DFLASH_MODEL_PATH")"
        cmd+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DFLASH_MODEL_PATH"
            --speculative-eagle-topk 1 --speculative-num-steps "$((_block - 1))"
            --speculative-num-draft-tokens "$_block")
        echo "[qwen3.8-27b] DFLASH (block ${_block})" >&2
        ;;
    mtp)
        MTP_NUM_STEPS="${MTP_NUM_STEPS:-3}"
        cmd+=(--speculative-algorithm MTP --speculative-num-steps "$MTP_NUM_STEPS" --speculative-draft-model-path "$MODEL_PATH")
        echo "[qwen3.8-27b] MTP (steps=${MTP_NUM_STEPS})" >&2
        ;;
    suffix)
        SUFFIX_NUM_DRAFT_TOKENS="${SUFFIX_NUM_DRAFT_TOKENS:-8}"
        cmd+=(--speculative-algorithm SUFFIX --speculative-num-steps "$SUFFIX_NUM_DRAFT_TOKENS"
            --speculative-num-draft-tokens "$((SUFFIX_NUM_DRAFT_TOKENS + 1))")
        echo "[qwen3.8-27b] SUFFIX (${SUFFIX_NUM_DRAFT_TOKENS} drafts)" >&2
        ;;
esac

if [[ -z "${MAX_CUDAGRAPH_CAPTURE_SIZE+x}" ]]; then
    if [[ "$MAX_NUM_SEQS" -gt 128 ]]; then
        MAX_CUDAGRAPH_CAPTURE_SIZE=128
    else
        MAX_CUDAGRAPH_CAPTURE_SIZE=""
    fi
fi
if [[ -n "$MAX_CUDAGRAPH_CAPTURE_SIZE" ]]; then
    cmd+=(--max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE")
fi
if [[ -n "${EXTRA_SERVE_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    _extra=($EXTRA_SERVE_ARGS)
    cmd+=("${_extra[@]}")
fi
echo "[qwen3.8-27b] CUDA_DEVICES=${CUDA_DEVICES} TP=${TENSOR_PARALLEL_SIZE} MAX_MODEL_LEN=${MAX_MODEL_LEN} MAX_NUM_SEQS=${MAX_NUM_SEQS} KV=${KV_CACHE_DTYPE:-engine} attn=${ATTENTION_BACKEND:-auto} spec=${_spec}" >&2
exec "${cmd[@]}"
