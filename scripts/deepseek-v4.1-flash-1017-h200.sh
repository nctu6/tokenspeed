#!/usr/bin/env bash
#
# deepseek-v4.1-flash-1017-h200.sh -- serve DeepSeek-V4.1-Flash-1214 on H200 (sm90, TP=4)
# =============================================================================
#
# Dedicated Hopper (sm90) launcher for the DeepSeek-V4.1-Flash-1214 checkpoint
# on an 8x H200 node. Same knobs and structure as
# scripts/deepseek-v4.1-flash-1017.sh, but every sm90 choice is fixed here and
# the script exits when the first GPU is not sm90, instead of resolving
# defaults by arch. The shared script is unchanged for the other platforms.
#
# Fixed sm90 choices (overridable only where a variable is listed below):
#   - Attention/cache: the engine's sm90 path (FlashMLA, `v4` cache format);
#     nothing to select here.
#   - Dense projections: BF16 weights widened from the checkpoint (sm90 has no
#     32-wide FP8 block GEMM); nothing to select here.
#   - MoE: --moe-backend deep_gemm_fp4, plain TP (no expert parallel). The
#     routed experts stay MXFP4 in memory (68 GB/GPU at TP=4) and run on
#     DeepGEMM's SM90 FP8 x FP4 grouped GEMM with FP8 activations; the
#     per-rank intermediate size of 576 needs no padding. Measured on H200
#     (tokenspeed_h200.md): about 1.6x faster MoE than Marlin W4A16 at 4-8k
#     tokens per round, and it fits at the default MAX_NUM_SEQS. Alternatives:
#     MOE_BACKEND=marlin (W4A16, BF16 activations, no activation rounding);
#     MOE_BACKEND=flashinfer_cutlass pads 576 to 640 (+11% expert weight
#     bytes), which leaves no KV pages next to the 1024-request reserve (it
#     fits at MAX_NUM_SEQS=512).
#   - Engram tables (~203 GB FP8): host memory (--engram-host-table). Sharded on
#     GPU they add ~51 GB/GPU at TP=4 on top of ~77 GB/GPU of weights that cannot
#     be offloaded, which leaves no KV budget on 141 GB cards.
#   - Scheduling: 1024 sequences and 8192-token prefill chunks, the limits a
#     vLLM server for this checkpoint on H200 uses by default, so the two can
#     be compared at the same concurrency.
#   - Short prompts first (--enable-short-prefill-first): new prompts are
#     admitted by uncached tokens, so a short turn does not queue behind every
#     8192-token chunk of a cold 100k+-token prompt (agentX C=16 TTFT p99 1684
#     -> 1475 ms in tokenspeed_h200.md).
#   - Adaptive DSpark verification (ADAPTIVE_DSPARK=1): from 32 decodes per
#     rank, each step verifies a confidence-allocated subset of the draft rows
#     on a graph whose measured cost is at most 0.68 of the full-width step
#     (docs/guides/dsv41-adaptive-dspark.md). Requests whose drafts keep
#     failing advance about one token per step, so this cuts their
#     inter-token latency (RAG C=128 ITL p99 72 -> 55 ms). Startup captures
#     the extra decode graphs (about 16 min) and measures their costs (about
#     25 min, cached under $XDG_CACHE_HOME/tokenspeed/adaptive-dspark).
#   - Prefill gate (PREFILL_GATE=1): small prompt arrivals are batched into
#     prefill windows every 2 to 4 rounds (--prefill-attempt-interval 2
#     --prefill-any-attempt-interval 4 --prefill-single-round) instead of one
#     prefill round per arrival, which stalls every decoding request; a backlog
#     of 4096 or more waiting prompt tokens bypasses the windows
#     (--prefill-open-backlog-tokens 4096), so a burst still drains at full
#     chunk size; the gate holds prefill only while a rank decodes at least 48
#     requests (--prefill-gate-min-decode-requests 48), so a small batch keeps
#     its TTFT (RAG C=16 TTFT p50 121 -> 85 ms). docs/design/prefill-delay.md;
#     RAG C=256 ITL p50 42.2 -> 40.5 ms and TTFT p50 +150 ms in
#     tokenspeed_h200.md.
#   - TP must be 4 or 8 and match the CUDA_DEVICES count. TP=2 needs ~154 GB/GPU
#     for the non-offloadable weights and cannot fit an H200.
#
# Host environment (not a TokenSpeed gate): the AWS OFI NCCL plugin
# (libnccl-net.so, on the system loader path of AWS images) is mapped next to
# torch's libnccl.so.2 at NCCL init, and deep_ep's import-time check aborts on
# any two libnccl* mappings ("Duplicate NCCL runtime"). A single node needs no
# network plugin, so NCCL_NET_PLUGIN=none keeps it out and deep_ep's check
# (including its NCCL version comparison) stays on. Do not use
# EP_SUPPRESS_NCCL_CHECK=1: it disables that whole check.
#
# Env vars (defaults in parentheses):
#   MODEL_PATH           (/workspace/models/deepseek-ai/DeepSeek-V4.1-Flash-1214)
#                        must be an existing directory. The default is the
#                        layout of one host: set MODEL_PATH to your checkpoint.
#   SERVED_MODEL_NAME    (DeepSeek-V4.1-Flash-1214) SPACE-separated for several names.
#   HOST_PORT            (8977) the script exits if it is in use.
#   CUDA_DEVICES         (0,1,2,3)
#   TENSOR_PARALLEL_SIZE (4) must match the CUDA_DEVICES count; 4 or 8.
#   MOE_BACKEND          (deep_gemm_fp4) any --moe-backend value. mega_moe is not
#                        available on sm90.
#   ENABLE_DSPARK        (1) --speculative-algorithm DSPARK; 0 to disable.
#   ADAPTIVE_DSPARK      (1) adaptive DSpark verification (needs ENABLE_DSPARK=1);
#                        0 verifies every draft row.
#   DSPARK_DRAFT_SAMPLING (block) how DSpark proposes and verifies under
#                        sampling (docs/guides/dsv41-dspark-sampled-draft.md):
#                        greedy = greedy block, exact-match verify (flashinfer
#                        sampler); coupled = each block step drawn with the
#                        verifier's Gumbel noise (triton sampler); block =
#                        coupled draft + block verification (triton_full
#                        sampler; combines with ADAPTIVE_DSPARK=1; all-greedy
#                        batches take an argmax route without block work).
#                        coupled needs ADAPTIVE_DSPARK=0. Without DSpark set
#                        greedy.
#   SHORT_PREFILL_FIRST  (1) 0 keeps prompt admission in arrival order.
#   PREFILL_GATE         (1) 0 plans prefill on every round.
#   PREFILL_BACKLOG_DECODE_ROUNDS (2; 0 when PREFILL_GATE=0) passes
#                        --prefill-backlog-decode-rounds K: a long prompt that is
#                        draining chunk by chunk (resident backlog >= 4096 tokens)
#                        yields K decode-only rounds after each chunk while requests
#                        decode; queued short prompts still drain at full speed. At
#                        1M / 512 on H200 it cuts the no-delay agentX C=64 ITL p99
#                        from 149-239 to 56-79 ms (vLLM 0.35.0: 82) and costs
#                        nothing on RAG or full agentX. K trades the long
#                        prompt's TTFT for the decoders' ITL tail (no-delay
#                        agentX C=32, 1214: K=1 TTFT p99 4.5 s / ITL p99 69 ms,
#                        K=2 7.2 s / 49 ms, K=3 9.5 s / 42 ms); 2 keeps both
#                        tails under vLLM 0.35.0 at C=16 and C=64. 0 disables.
#                        Needs PREFILL_GATE=1.
#   PREFILL_BACKLOG_SMALL_BATCH_REQUESTS (24; 0 when PREFILL_BACKLOG_DECODE_ROUNDS=0;
#                        0 = off) passes
#                        --prefill-backlog-small-batch-requests N and
#                        PREFILL_BACKLOG_SMALL_BATCH_DECODE_ROUNDS (3) passes
#                        --prefill-backlog-small-batch-decode-rounds: while every
#                        rank decodes fewer than N requests, a draining long
#                        prompt yields that many decode-only rounds instead of
#                        PREFILL_BACKLOG_DECODE_ROUNDS. Needs
#                        PREFILL_BACKLOG_DECODE_ROUNDS >= 1.
#   MIXED_MIN_PREFILL_TOKENS (0 = every round mixes) M > 0 passes
#                        --mixed-min-prefill-tokens M: a round carries the decodes
#                        only when its prefill work is at least M prompt tokens;
#                        a smaller prefill round runs alone. Needs
#                        MIXED_PREFILL_TOKEN_BUDGET >= M.
#   MIXED_PREFILL_TOKEN_BUDGET (0 = off) N > 0 passes --enable-mixed-batch
#                        --mixed-prefill-token-budget N, and with ENABLE_DSPARK=1
#                        also --dsv41-dspark-mixed-draft-graph: a round with
#                        decodes also carries up to N prompt tokens, so the
#                        decoders no longer wait for a separate extend forward.
#                        N = 8192 (the chunk size) on H200, production flags, one
#                        pair of arms (tokenspeed_h200.md, round 68): AgentX
#                        no-delay C=32 +5.3 %, C=64 +7.8 %, RAG C=64 +6.8 %, RAG
#                        C=256 +20 %, ITL p99 -19 %, C=1 and C=8 tie; but TTFT p50
#                        +10-30 % (a small chunk beside decodes is a host-bound
#                        mixed forward) and AgentX full C=8 -7.8 %. Smaller
#                        budgets lose (1024: C=32 -40 %; 2048: -10 %). Off by
#                        default because of those two regressions.
#   MIXED_DECODE_GRAPH   (0) 1 passes --dsv41-mixed-decode-graph: the decode rows
#                        of a mixed round attend from one CUDA graph per layer
#                        and decode batch size (up to 64) instead of the eager
#                        DECODE attention in each attention break, which cuts
#                        the mixed forward's host launch time. Needs
#                        MIXED_PREFILL_TOKEN_BUDGET > 0.
#   MIXED_BACKLOG_DECODE_ROUNDS (unset = off) N >= 0 passes
#                        --prefill-backlog-mixed-decode-rounds N: with mixed rounds,
#                        the decode-only rounds that follow a prefill round of a
#                        draining long prompt, replacing PREFILL_BACKLOG_DECODE_ROUNDS
#                        and the small-batch rounds (0 = none: a mixed round already
#                        steps every decode). Needs MIXED_PREFILL_TOKEN_BUDGET > 0
#                        and PREFILL_BACKLOG_DECODE_ROUNDS >= 1.
#   DECODE_ATTN_KERNEL   (h16) h16 runs DeepGEMM's SM90 16-head sparse decode
#                        kernel on the unpadded 16 local heads of each TP rank
#                        (FlashMLA pads them to 64 and does 4x the MMA work; at
#                        RAG C=512 on H200: ITL p50 58 vs 60.5-61.8 ms, +4-5 %
#                        tok/s, and no KV arena cost). flashmla keeps the padded
#                        FlashMLA kernel. See
#                        docs/design/deepseek-v41-context-parallelism.md.
#   PREFILL_ATTN_KERNEL  (h16) h16 runs DeepGEMM's SM90 16-head sparse prefill
#                        kernel on the unpadded 16 local heads of each TP rank:
#                        four query tokens share each WGMMA and the KV rows
#                        their selections have in common are gathered once
#                        (FlashMLA pads the heads to 64; on H200: 128 x 612-token
#                        burst -12 %, RAG C=512 ITL p50 54.6 vs 57.3 ms). flashmla
#                        keeps the padded FlashMLA kernel.
#   INDEXER_QCP          (1) passes --deepseek-v41-indexer-query-parallel-size
#                        TENSOR_PARALLEL_SIZE: every rank scores one interleaved
#                        quarter (or eighth) of the query rows of a prefill chunk
#                        with at least 1024 rows over a history of 8192+ compressed
#                        rows (32K+ tokens) and the top-k ids are all-gathered. The
#                        indexer scoring otherwise repeats on every rank. H200, 100K
#                        cached tokens: 4K new tokens -7.5 ms, 8K -16 ms. Works with
#                        the prefill graph (the scoring runs in the eager break).
#                        0 keeps the replicated scoring.
#   DECODE_ATTN_EXCHANGE_MIN_TOKENS (0) with DECODE_ATTN_KERNEL=flashmla only:
#                        decode graph shapes of at least this many rows regroup
#                        attention heads over the TP group (about -1.6 % ITL p50
#                        at RAG C=512, 13 % fewer KV blocks; superseded by h16).
#   ENABLE_PREFIX_CACHING (1) 0 passes --disable-prefix-caching.
#   ENABLE_KVSTORE       (0) 0 passes --disable-kvstore.
#   DTYPE                (bfloat16)
#   MAX_MODEL_LEN        (262144) 1048576 does not fit: the V4.1 decode tables
#                        are reserved per request slot, MAX_NUM_SEQS x MAX_MODEL_LEN.
#   MAX_TOTAL_TOKENS     (8154069) an upper bound; the engine sizes the KV cache
#                        from its memory budget below it (about 3.7 M tokens
#                        per rank with the other defaults).
#   MAX_NUM_SEQS         (1024)
#   CHUNKED_PREFILL_SIZE (8192)
#   MAX_CUDAGRAPH_CAPTURE_SIZE (512) decode batches above it run without a
#                        graph. Larger caps cost KV pages: every graph is priced
#                        into the cache budget before the cache is sized.
#   GPU_MEMORY_UTILIZATION (empty: engine default)
#   REASONING_PARSER     (deepseek_v41) empty to omit.
#   TOOL_CALL_PARSER     (deepseek_v41) empty to omit.
#   ENGRAM_HOST_TABLE    (1) 0 keeps the Engram tables on the GPUs.
#   ENGRAM_HOST_TABLE_LAYOUT (sharded) auto|shared|sharded.
#   LANGUAGE_MODEL_ONLY  (empty = multimodal) 1 adds --language-model-only.
#   NCCL_NET_PLUGIN      (none) see above.
#   PYTORCH_ALLOC_CONF   (graph_capture_record_stream_reuse:True) CUDA caching
#                        allocator options. The setting lets a graph capture
#                        reuse blocks freed after a cross-stream use; without it
#                        every layer's transient tensors open a new segment in
#                        the graph pool, and decode graphs to 512 leave no KV
#                        pages with 1024 request slots.
#   VENV_DIR             (./.venv)
#   EXTRA_SERVE_ARGS     extra serve args (space-separated), appended verbatim,
#                        e.g. EXTRA_SERVE_ARGS="--allow-reload-forward" to apply
#                        forward/kernel edits with `ts reload-forward`.
#
# Usage:
#   ./scripts/deepseek-v4.1-flash-1017-h200.sh
#   EXTRA_SERVE_ARGS=--allow-reload-forward ./scripts/deepseek-v4.1-flash-1017-h200.sh
#   ENABLE_DSPARK=0 ADAPTIVE_DSPARK=0 ./scripts/deepseek-v4.1-flash-1017-h200.sh
#   MOE_BACKEND=auto ./scripts/deepseek-v4.1-flash-1017-h200.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
# scripts/ lives one level below the repo root; keep .venv at REPO_ROOT.
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"
# Scratch files (JIT caches, logs) stay inside the repo.
export TMPDIR="${TMPDIR:-$REPO_ROOT/tmp}"
mkdir -p "$TMPDIR"

MODEL_PATH="${MODEL_PATH:-/workspace/models/deepseek-ai/DeepSeek-V4.1-Flash-1214}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1214}"
HOST_PORT="${HOST_PORT:-8977}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
MOE_BACKEND="${MOE_BACKEND:-deep_gemm_fp4}"
ENABLE_DSPARK="${ENABLE_DSPARK:-1}"
ADAPTIVE_DSPARK="${ADAPTIVE_DSPARK:-1}"
DSPARK_DRAFT_SAMPLING="${DSPARK_DRAFT_SAMPLING:-block}"
SHORT_PREFILL_FIRST="${SHORT_PREFILL_FIRST:-1}"
PREFILL_GATE="${PREFILL_GATE:-1}"
if [[ "$PREFILL_GATE" == "1" ]]; then
    PREFILL_BACKLOG_DECODE_ROUNDS="${PREFILL_BACKLOG_DECODE_ROUNDS:-2}"
else
    PREFILL_BACKLOG_DECODE_ROUNDS="${PREFILL_BACKLOG_DECODE_ROUNDS:-0}"
fi
if [[ "$PREFILL_BACKLOG_DECODE_ROUNDS" == "0" ]]; then
    PREFILL_BACKLOG_SMALL_BATCH_REQUESTS="${PREFILL_BACKLOG_SMALL_BATCH_REQUESTS:-0}"
else
    PREFILL_BACKLOG_SMALL_BATCH_REQUESTS="${PREFILL_BACKLOG_SMALL_BATCH_REQUESTS:-24}"
fi
PREFILL_BACKLOG_SMALL_BATCH_DECODE_ROUNDS="${PREFILL_BACKLOG_SMALL_BATCH_DECODE_ROUNDS:-3}"
DECODE_ATTN_EXCHANGE_MIN_TOKENS="${DECODE_ATTN_EXCHANGE_MIN_TOKENS:-0}"
DECODE_ATTN_KERNEL="${DECODE_ATTN_KERNEL:-h16}"
PREFILL_ATTN_KERNEL="${PREFILL_ATTN_KERNEL:-h16}"
INDEXER_QCP="${INDEXER_QCP:-1}"
MIXED_PREFILL_TOKEN_BUDGET="${MIXED_PREFILL_TOKEN_BUDGET:-0}"
MIXED_MIN_PREFILL_TOKENS="${MIXED_MIN_PREFILL_TOKENS:-0}"
MIXED_DECODE_GRAPH="${MIXED_DECODE_GRAPH:-0}"
MIXED_BACKLOG_DECODE_ROUNDS="${MIXED_BACKLOG_DECODE_ROUNDS:-}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
ENABLE_KVSTORE="${ENABLE_KVSTORE:-0}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-8154069}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1024}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-8192}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-512}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-}"
REASONING_PARSER="${REASONING_PARSER-deepseek_v41}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER-deepseek_v41}"
ENGRAM_HOST_TABLE="${ENGRAM_HOST_TABLE-1}"
ENGRAM_HOST_TABLE_LAYOUT="${ENGRAM_HOST_TABLE_LAYOUT:-sharded}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY-}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "ERROR: MODEL_PATH='$MODEL_PATH' is not a directory. Set MODEL_PATH to the checkpoint." >&2
    exit 1
fi
# Fail fast when HOST_PORT is taken (another server, possibly another user's).
if (exec 3<>"/dev/tcp/127.0.0.1/${HOST_PORT}") 2>/dev/null; then
    echo "ERROR: port ${HOST_PORT} is already in use. Set HOST_PORT to a free port, e.g. HOST_PORT=18778 $0" >&2
    exit 1
fi
if [[ "${TENSOR_PARALLEL_SIZE}" != "4" && "${TENSOR_PARALLEL_SIZE}" != "8" ]]; then
    echo "ERROR: TENSOR_PARALLEL_SIZE='${TENSOR_PARALLEL_SIZE}' must be 4 or 8 (TP=2 cannot hold the weights on 141 GB GPUs)." >&2
    exit 1
fi
_NDEV="$(awk -F',' '{print NF}' <<<"$CUDA_DEVICES")"
if [[ "${_NDEV}" -ne "${TENSOR_PARALLEL_SIZE}" ]]; then
    echo "ERROR: CUDA_DEVICES='$CUDA_DEVICES' has ${_NDEV} device(s) but TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE}." >&2
    exit 1
fi
for _flag in ENABLE_DSPARK ADAPTIVE_DSPARK SHORT_PREFILL_FIRST PREFILL_GATE ENABLE_PREFIX_CACHING ENABLE_KVSTORE; do
    if [[ "${!_flag}" != "0" && "${!_flag}" != "1" ]]; then
        echo "ERROR: ${_flag} must be 0 or 1." >&2
        exit 1
    fi
done
if [[ ! "$PREFILL_BACKLOG_DECODE_ROUNDS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: PREFILL_BACKLOG_DECODE_ROUNDS must be a non-negative integer." >&2
    exit 1
fi
if [[ "$PREFILL_BACKLOG_DECODE_ROUNDS" != "0" && "$PREFILL_GATE" != "1" ]]; then
    echo "ERROR: PREFILL_BACKLOG_DECODE_ROUNDS needs PREFILL_GATE=1." >&2
    exit 1
fi
if [[ ! "$MIXED_PREFILL_TOKEN_BUDGET" =~ ^[0-9]+$ ]]; then
    echo "ERROR: MIXED_PREFILL_TOKEN_BUDGET must be a non-negative integer." >&2
    exit 1
fi
if [[ ! "$MIXED_MIN_PREFILL_TOKENS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: MIXED_MIN_PREFILL_TOKENS must be a non-negative integer." >&2
    exit 1
fi
if [[ -n "$MIXED_BACKLOG_DECODE_ROUNDS" ]]; then
    if [[ ! "$MIXED_BACKLOG_DECODE_ROUNDS" =~ ^[0-9]+$ ]]; then
        echo "ERROR: MIXED_BACKLOG_DECODE_ROUNDS must be a non-negative integer." >&2
        exit 1
    fi
    if [[ "$MIXED_PREFILL_TOKEN_BUDGET" == "0" || "$PREFILL_BACKLOG_DECODE_ROUNDS" == "0" ]]; then
        echo "ERROR: MIXED_BACKLOG_DECODE_ROUNDS needs MIXED_PREFILL_TOKEN_BUDGET > 0 and PREFILL_BACKLOG_DECODE_ROUNDS >= 1." >&2
        exit 1
    fi
fi
if [[ "$MIXED_DECODE_GRAPH" != "0" && "$MIXED_DECODE_GRAPH" != "1" ]]; then
    echo "ERROR: MIXED_DECODE_GRAPH must be 0 or 1." >&2
    exit 1
fi
if [[ "$MIXED_DECODE_GRAPH" == "1" && "$MIXED_PREFILL_TOKEN_BUDGET" == "0" ]]; then
    echo "ERROR: MIXED_DECODE_GRAPH needs MIXED_PREFILL_TOKEN_BUDGET > 0." >&2
    exit 1
fi
if [[ "$MIXED_MIN_PREFILL_TOKENS" != "0" && "$MIXED_PREFILL_TOKEN_BUDGET" == "0" ]]; then
    echo "ERROR: MIXED_MIN_PREFILL_TOKENS needs MIXED_PREFILL_TOKEN_BUDGET > 0." >&2
    exit 1
fi
for _flag in PREFILL_BACKLOG_SMALL_BATCH_REQUESTS PREFILL_BACKLOG_SMALL_BATCH_DECODE_ROUNDS; do
    if [[ ! "${!_flag}" =~ ^[0-9]+$ ]]; then
        echo "ERROR: ${_flag} must be a non-negative integer." >&2
        exit 1
    fi
done
if [[ "$PREFILL_BACKLOG_SMALL_BATCH_REQUESTS" != "0" ]]; then
    if [[ "$PREFILL_BACKLOG_DECODE_ROUNDS" == "0" ]]; then
        echo "ERROR: PREFILL_BACKLOG_SMALL_BATCH_REQUESTS needs PREFILL_BACKLOG_DECODE_ROUNDS >= 1." >&2
        exit 1
    fi
    if [[ "$PREFILL_BACKLOG_SMALL_BATCH_DECODE_ROUNDS" == "0" ]]; then
        echo "ERROR: PREFILL_BACKLOG_SMALL_BATCH_DECODE_ROUNDS must be >= 1." >&2
        exit 1
    fi
fi
if [[ ! "$DECODE_ATTN_EXCHANGE_MIN_TOKENS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: DECODE_ATTN_EXCHANGE_MIN_TOKENS must be a non-negative integer." >&2
    exit 1
fi
case "$DECODE_ATTN_KERNEL" in
    flashmla | h16) ;;
    *)
        echo "ERROR: DECODE_ATTN_KERNEL must be flashmla or h16." >&2
        exit 1
        ;;
esac
case "$PREFILL_ATTN_KERNEL" in
    flashmla | h16) ;;
    *)
        echo "ERROR: PREFILL_ATTN_KERNEL must be flashmla or h16." >&2
        exit 1
        ;;
esac
if [[ "$DECODE_ATTN_KERNEL" == "h16" && "$DECODE_ATTN_EXCHANGE_MIN_TOKENS" != "0" ]]; then
    echo "ERROR: DECODE_ATTN_KERNEL=h16 excludes DECODE_ATTN_EXCHANGE_MIN_TOKENS" \
        "(set DECODE_ATTN_KERNEL=flashmla to use the exchange)." >&2
    exit 1
fi
case "$DSPARK_DRAFT_SAMPLING" in
    greedy | coupled | block) ;;
    *)
        echo "ERROR: DSPARK_DRAFT_SAMPLING must be greedy, coupled or block." >&2
        exit 1
        ;;
esac
# This launcher is sm90 only: refuse any other GPU instead of picking defaults.
_FIRST_DEVICE="$(echo "${CUDA_DEVICES%%,*}" | tr -d '[:space:]')"
_CUDA_CAP="$(nvidia-smi --id="$_FIRST_DEVICE" --query-gpu=compute_cap --format=csv,noheader,nounits \
    | head -1 | tr -d '[:space:]')"
if [[ "$_CUDA_CAP" != "9.0" ]]; then
    echo "ERROR: GPU ${_FIRST_DEVICE} has compute capability '${_CUDA_CAP}', expected 9.0 (sm90). Use scripts/deepseek-v4.1-flash-1017.sh for other GPUs." >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export FLASHINFER_DISABLE_VERSION_CHECK=1
export HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-}"
# Keep the AWS OFI NCCL plugin out of the process; see the header.
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-none}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-graph_capture_record_stream_reuse:True}"

if [[ -f "$VENV_DIR/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
else
    echo "ERROR: no venv at $VENV_DIR. Run ./scripts/install.sh (it builds sm90 kernels) or set VENV_DIR." >&2
    exit 1
fi

echo "[deepseek-v4.1-flash-1017-h200] arch=sm90 CUDA_DEVICES=${CUDA_DEVICES} TP=${TENSOR_PARALLEL_SIZE} moe_backend=${MOE_BACKEND} dspark=${ENABLE_DSPARK} adaptive_dspark=${ADAPTIVE_DSPARK} dspark_draft_sampling=${DSPARK_DRAFT_SAMPLING} short_prefill_first=${SHORT_PREFILL_FIRST} prefill_gate=${PREFILL_GATE} kvstore=${ENABLE_KVSTORE} prefix_caching=${ENABLE_PREFIX_CACHING} MAX_MODEL_LEN=${MAX_MODEL_LEN} MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS} MAX_NUM_SEQS=${MAX_NUM_SEQS} cudagraph_cap=${MAX_CUDAGRAPH_CAPTURE_SIZE} gpu_mem_util=${GPU_MEMORY_UTILIZATION:-engine_default} engram_host_table=${ENGRAM_HOST_TABLE:-off} lm_only=${LANGUAGE_MODEL_ONLY:-off} NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN} port=${HOST_PORT} model=${MODEL_PATH}" >&2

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
    --moe-backend "$MOE_BACKEND"
)
if [[ "$ENABLE_PREFIX_CACHING" == "1" ]]; then
    cmd+=(--enable-prefix-caching)
else
    cmd+=(--disable-prefix-caching)
fi
if [[ "$ENABLE_KVSTORE" == "0" ]]; then
    cmd+=(--disable-kvstore)
fi
if [[ -n "$ENGRAM_HOST_TABLE" && "$ENGRAM_HOST_TABLE" != "0" ]]; then
    cmd+=(--engram-host-table --engram-host-table-layout "$ENGRAM_HOST_TABLE_LAYOUT")
fi
if [[ -n "$LANGUAGE_MODEL_ONLY" && "$LANGUAGE_MODEL_ONLY" != "0" ]]; then
    cmd+=(--language-model-only)
fi
if [[ "$ENABLE_DSPARK" == "1" ]]; then
    # Same-checkpoint draft; the block width comes from the checkpoint.
    cmd+=(--speculative-algorithm DSPARK)
fi
if [[ "$ADAPTIVE_DSPARK" == "1" ]]; then
    if [[ "$ENABLE_DSPARK" != "1" ]]; then
        echo "ERROR: ADAPTIVE_DSPARK=1 needs ENABLE_DSPARK=1 (set ADAPTIVE_DSPARK=0)." >&2
        exit 1
    fi
    # No --dsv41-dspark-max-step-fraction: at 32 decodes per rank the 0.68 bound
    # admits only about 2 query rows per request (round 51: 1.9 tokens/step vs 5.8).
    cmd+=(--enable-dsv41-adaptive-dspark --dsv41-dspark-min-batch-size 32)
fi
if [[ "$DSPARK_DRAFT_SAMPLING" != "greedy" ]]; then
    if [[ "$ENABLE_DSPARK" != "1" ]]; then
        echo "ERROR: DSPARK_DRAFT_SAMPLING=$DSPARK_DRAFT_SAMPLING needs ENABLE_DSPARK=1 (set DSPARK_DRAFT_SAMPLING=greedy)." >&2
        exit 1
    fi
    if [[ "$DSPARK_DRAFT_SAMPLING" == "coupled" && "$ADAPTIVE_DSPARK" == "1" ]]; then
        echo "ERROR: DSPARK_DRAFT_SAMPLING=coupled needs ADAPTIVE_DSPARK=0." >&2
        exit 1
    fi
    if [[ "$DSPARK_DRAFT_SAMPLING" == "coupled" ]]; then
        cmd+=(--sampling-backend triton --dsv41-dspark-coupled-draft)
    else
        cmd+=(--sampling-backend triton_full --dsv41-dspark-coupled-draft
            --dsv41-dspark-block-verify)
    fi
fi
if [[ "$DECODE_ATTN_EXCHANGE_MIN_TOKENS" != "0" ]]; then
    cmd+=(--deepseek-v41-decode-attention-exchange-min-tokens
        "$DECODE_ATTN_EXCHANGE_MIN_TOKENS")
fi
cmd+=(--deepseek-v41-decode-attention-kernel "$DECODE_ATTN_KERNEL")
cmd+=(--deepseek-v41-prefill-attention-kernel "$PREFILL_ATTN_KERNEL")
if [[ "$INDEXER_QCP" == "1" ]]; then
    cmd+=(--deepseek-v41-indexer-query-parallel-size "$TENSOR_PARALLEL_SIZE")
fi
if [[ "$SHORT_PREFILL_FIRST" == "1" ]]; then
    cmd+=(--enable-short-prefill-first)
fi
if [[ "$PREFILL_GATE" == "1" ]]; then
    cmd+=(--prefill-attempt-interval 2 --prefill-any-attempt-interval 4
        --prefill-single-round --prefill-open-backlog-tokens 4096
        --prefill-gate-min-decode-requests 48)
    if [[ "$PREFILL_BACKLOG_DECODE_ROUNDS" != "0" ]]; then
        cmd+=(--prefill-backlog-decode-rounds "$PREFILL_BACKLOG_DECODE_ROUNDS")
        if [[ "$PREFILL_BACKLOG_SMALL_BATCH_REQUESTS" != "0" ]]; then
            cmd+=(--prefill-backlog-small-batch-requests
                "$PREFILL_BACKLOG_SMALL_BATCH_REQUESTS"
                --prefill-backlog-small-batch-decode-rounds
                "$PREFILL_BACKLOG_SMALL_BATCH_DECODE_ROUNDS")
        fi
    fi
fi
if [[ "$MIXED_PREFILL_TOKEN_BUDGET" != "0" ]]; then
    cmd+=(--enable-mixed-batch --mixed-prefill-token-budget "$MIXED_PREFILL_TOKEN_BUDGET")
    if [[ "$MIXED_MIN_PREFILL_TOKENS" != "0" ]]; then
        cmd+=(--mixed-min-prefill-tokens "$MIXED_MIN_PREFILL_TOKENS")
    fi
    if [[ "$ENABLE_DSPARK" == "1" ]]; then
        cmd+=(--dsv41-dspark-mixed-draft-graph)
    fi
    if [[ "$MIXED_DECODE_GRAPH" == "1" ]]; then
        cmd+=(--dsv41-mixed-decode-graph)
    fi
    if [[ -n "$MIXED_BACKLOG_DECODE_ROUNDS" ]]; then
        cmd+=(--prefill-backlog-mixed-decode-rounds "$MIXED_BACKLOG_DECODE_ROUNDS")
    fi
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
# Extra serve args (space-separated), e.g. EXTRA_SERVE_ARGS="--allow-reload-forward".
if [[ -n "${EXTRA_SERVE_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    _extra=($EXTRA_SERVE_ARGS)
    cmd+=("${_extra[@]}")
fi
exec "${cmd[@]}"
