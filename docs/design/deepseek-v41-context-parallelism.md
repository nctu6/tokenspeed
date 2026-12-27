# DeepSeek V4.1 context parallelism

V4.1 has three independent responsibilities: QCP partitions prefill queries,
KVP partitions persistent global KV and indexer K pages, and DCP computes
decode attention over those pages. All groups are subgroups of attention TP;
these modes do not add devices.

## Query computation

The model-specific indexer QCP path interleaves query rows across attention TP
before indexer query/weight projection. Each rank scores its local queries
against the complete logical history. Logical Top-k IDs and lengths are
gathered back in original row order. The candidate-producing Full indexer and
CED-tail Reindex remain on their existing paths.

Attention QCP exchanges local-head queries for a contiguous subset of query
rows with all heads. Selected prefill attention computes that subset, then an
inverse exchange restores the TP head layout. SWA-only and global-attention
layers have separate minimum query counts to amortize communication.

These are operator-local partitions. Hidden states, Engram, MoE, compressor
work, and DSpark auxiliary states retain their existing layouts. The
model-wide `--query-context-parallel-size` layout below is separate; the two
cannot be enabled together.

## Model-wide QCP

On the PD prefill role, `--query-context-parallel-size` shards each extend
forward's rows in per-request zigzag order over attention TP (`QueryShardPlan`), from
the embedding through the final norm. Attention heads stay replicated, so a
rank attends its own rows with every head against the complete history and
no partial attention is merged. Backend metadata, positions and cache
coordinates always describe the complete span; only compute rows are local.

- Cache production uses the complete span. Compressor projections and SWA
  rows are gathered before pooling and cache writes, so every rank writes the
  same rows (owner-masked under KVP). Gathered rows are restored to span
  order before compressor pairing, SWA planning, or cache writes. A rank boundary is never a cache prefix
  or a compressor pairing boundary.
- CED narrowing keeps each retained row on the rank that owned it in the
  encoder: the decoder plan retains the original row owners and gathers
  selected rows back into canonical order, without redistribution. The backend plans these row maps once
  per forward from host spans.
- Ranks without local rows still join every collective: projection and SWA
  gathers, KVP history gathers, Engram and MoE.
- Engram gathers hash IDs and reduce-scatters the table contributions back to
  local rows. The output gathers only the sampled rows. With DSpark it also
  restores gathered CED taps to span order, so the drafter writes the
  replicated SWA-window fields from complete rows.

KVP is either 1 (replicated KV) or equal to QCP, in which case every rank
gathers the same per-request history from the page owners. Model-wide QCP
requires eager, text-only pure prefill without PP.

## Cache ownership

The global ratio-1 and ratio-2 cache groups use existing page-cyclic KVP
ownership. Indexer K shares the ownership of its global KV group. Writes
translate virtual slots to local slots and mask nonowners; logical selections
remain valid across all owners. Prefix matching, allocation, transfer and
eviction continue to use LCM cache groups.

SWA, compressor tails and DSpark state remain replicated. Prefill materializes
one request's packed history at a time. Communication copies complete packed
pages, preserving quantized values and scale offsets without dequantizing
and requantizing them.

## Decode computation

Decode and DSpark verification share the metadata-refresh path for eager
execution and CUDA Graph replay. Query heads are gathered across the KVP
group; each rank attends its owned global pages. Replicated SWA contributes
on one rank, and the attention sink is applied once when merging the partial
outputs by log-sum-exp.

On supported Hopper indexer paths, ordinary Full and Reindex compute local
Top-k candidates and merge their scores and logical IDs across ranks.
The candidate-producing Full source retains complete-history materialization
because its block maxima feed later Reindex layers. Unsupported native paths
also materialize history. This is exact distributed Top-k selection under the
kernel's score/tie rules, not a reduced candidate budget.

Graph decisions use static capacity bounds, never the current verify width as
a substitute for history length. Pointer-keyed selection and geometry caches
are scoped to one forward and invalidated by metadata refresh.

## Decode head exchange (replicated KV)
Under attention TP every rank holds `64 / W` query heads of every decode row
and the whole KV cache. FlashMLA's sparse decode kernel works on 64 heads per
row, so a rank with 16 heads (TP=4) pads them to 64 and does four times the
MMA work; on H200 at 1800 rows the kernel is compute bound on that padding
(644 us at 16 live heads, 619 us at 64, 917 us at 128). With
`--deepseek-v41-decode-attention-exchange-min-tokens N` (default 0 = off; superseded
by the 16-head kernel below, which is faster and needs no KV memory), a
decode forward (a CUDA graph shape) of at least `N` rows and a multiple of the
attention TP size regroups heads: one all-to-all hands every rank all 64 heads
of `rows / W` rows, the kernel runs unpadded on those rows with their own slot
and length slices and the gathered 64-head sink, and a second all-to-all
returns every rank its head block of all rows. The exchange is pure data
movement and heads are independent in attention, so the outputs equal the
padded kernel's up to the split-KV schedule of the smaller batch. Requires 64
heads in total, KVP 1 and the BF16 decode path (the fused FP8 decode and the
attention-fused output RoPE raise instead of falling back). Rows below the
threshold, or not divisible by the group, keep the padded kernel; the choice
depends on the graph shape only. The exchange adds NCCL all-to-all nodes to
every captured decode graph at or above the threshold (about 8-10 MB of graph
memory each), which shrinks the KV arena; choose the threshold with that in
mind.
## Decode 16-head kernel (replicated KV)

`--deepseek-v41-decode-attention-kernel h16` replaces the padding with a kernel
that takes the 16 local heads as they are: DeepGEMM's SM90
`sm90_sparse_mla_decode_h16` (see the dsv41 kernel README). It needs no schedule,
no head exchange and no all-to-all graph nodes, so the KV arena keeps its size,
and the model also skips `rope_pad_query`'s 4x padded query write. It excludes
`--deepseek-v41-decode-attention-exchange-min-tokens`, needs exactly 16 local
heads (64 heads at attention TP=4), KVP 1 and the BF16 decode path, and compiles
its kernel when the backend is created so no capture compiles it. The default is
`flashmla`; the H200 launcher (`DECODE_ATTN_KERNEL`) defaults to `h16`.
On H200 the attention kernel takes about 270 us per layer at 1800 rows against
610 us for padded FlashMLA (head exchange: 170 us plus about 290 us of
all-to-alls and copies), and 15-45 us against about 165 us for 8-256 rows.
Against the exchange at RAG C=512 it gave ITL p50 58.3 / 57.9 ms (60.5 / 60.9),
+4-5 % tok/s and, at agentX C=1, ITL p50 2.95-2.99 ms (3.13-3.16).
## Prefill 16-head kernel (replicated KV)
`--deepseek-v41-prefill-attention-kernel h16` does the same for the batched
prefill workspace path: DeepGEMM's SM90 `sm90_sparse_mla_prefill_h16` (see the
dsv41 kernel README) packs four query tokens into the 64 rows of each WGMMA
instead of padding 16 heads to 64, and gathers a workspace row that several of
those tokens select once. It reads the same workspace and `[SWA | history]`
indices as the FlashMLA call, so the batch layout, history reuse and output
rows are unchanged. It excludes query context parallelism
(`--deepseek-v41-attention-query-parallel-size`), needs exactly 16 local heads
and the BF16 output path (the fused FP8 prefill output is not served), and
compiles its kernels when the backend is created. The default is `flashmla`;
the H200 launcher (`PREFILL_ATTN_KERNEL`) defaults to `h16`. On H200 it cut a
burst of 128 prompts of ~612 tokens from 1880-1893 to 1637-1683 ms, a 10.5k-token
prefill from 220-224 to 204-206 ms, and RAG C=512 ITL p50 from 57.3 to 54.6 ms
(+4-6 % tok/s); agentX C=1 and C=64 were neutral.

## Configuration

For TP8, enable either or both operator-level QCP paths with:

```text
--deepseek-v41-indexer-query-parallel-size 8
--deepseek-v41-attention-query-parallel-size 8
--disable-prefill-graph
```

Each query size is either 1 (disabled) or the attention TP size. Indexer QCP
also requires sufficiently long query/history windows: at least 1024 query
rows over at least 8192 visible compressed rows (32K tokens at ratio 4). The
scoring and the top-k gather run inside the eager attention break, so the
indexer QCP works with the breakable prefill graph; only attention QCP needs
`--disable-prefill-graph`. The H200 launcher turns indexer QCP on
(`INDEXER_QCP=1`). On H200 TP4 with 100K cached tokens it cut an isolated
request's wall clock by 6 ms (2K new tokens), 7.5 ms (4K) and 16 ms (8K), and
left 1K-token requests unchanged. Attention thresholds
are set by `--deepseek-v41-attention-query-min-tokens` and
`--deepseek-v41-attention-query-swa-min-tokens`.

For V4.1 aggregated KVP+DCP, select the backend and matching sizes:

```text
--attention-backend deepseek_v41
--kv-parallel-size 8
--decode-context-parallel-size 8
```

KVP may be any supported divisor of attention TP. Shared launch validation
requires matching KVP/DCP sizes for aggregated and PD decode engines, and
separate prefill/decode rounds for aggregated DCP. QCP can be enabled with
either replicated or sharded KV. V4.1-specific restrictions are listed below.

For model-wide QCP on PD prefill, with the global cache replicated
(`--kv-parallel-size 1`) or sharded over the query group:

```text
--query-context-parallel-size 8
--kv-parallel-size 8
--disable-prefill-graph
--disaggregation-mode prefill
--disaggregation-layerwise-interval 0
```

PD prefill can use KVP with DCP size 1 and
`--disaggregation-layerwise-interval 0`. PD decode with KVP takes an equal DCP
size and runs the DCP decode path; prefill with KVP 1 or the same KVP feeds it
through the page-owner transfer planning. KVP requires eager prefill, no
mixed batches, and either no speculation or DSpark; with DSpark both roles
enable it, so the transfer carries the context windows. CUDA Graph decode is
supported.

## Validation and tradeoffs

Runtime tests cover query ordering, head exchange, packed-page transport,
cache ownership, metadata refresh and selection reuse. Kernel tests compare
partial outputs/LSE against a reference, local Top-k against replicated
scoring, and repeated graph replay with changing lengths. A four-GPU
reduced-model test (torchrun) checks model-wide QCP sampled outputs against
the unsharded model, and QCP with KVP against QCP with replicated KV exactly,
including empty query owners and CED narrowing.

QCP targets long-prefill latency. KVP trades communication for persistent KV
capacity; V4.1's small selected-attention workload does not imply a decode
speedup. Performance and model accuracy need paired workload measurements.
Changing collective/reduction order can change greedy outputs, so equal task
accuracy is not a claim of token-for-token equivalence.
