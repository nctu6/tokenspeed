# Deep sparse attention kernels

The DSA operators separate sparse-history selection from attention:

- `dsa_prefill_topk` and `dsa_decode_topk` score the index cache and produce
  padded global KV slots plus a live length for every query.
- `dsa_prefill` and `dsa_decode` consume those selected slots and read the
  latent KV cache.
- `dsa_plan` owns optional decode planning state.

AMD CDNA4/gfx950 and CDNA5/gfx1250 provide Gluon implementations for full
selected attention. The gfx1250 implementation supports BF16, E4M3, and E5M2
queries; dense or packed KV rows; page size 64; latent ranks 128 and 512; and
optional 64-wide RoPE. A zero RoPE width selects the same kernel path with the
RoPE storage, gathers, and score term compiled out.

GLM-5.3-Flash uses the zero-RoPE specialization with
`qk_nope_head_dim=256`, `kv_lora_rank=512`, and 16 local heads at TP4. Its
KPool selection has a configured width of 2048 and can append three tail
positions, so both prefill and decode accept padded slot widths 2048 through
2051. The live `topk_lens` value determines how many entries participate in
the online softmax; unused entries remain `-1`.

Portable Triton implementations remain the fallback for trait combinations
without a matching native registration.

## FlashInfer Prims-TS FP8 D576

The optional `flashinfer_prims` solution consumes native E4M3 queries and KV
without a BF16 conversion. It supports SM100/SM103, 1–128 local query heads,
latent dimension 512 with a 64-channel QK-only tail, page size 64, top-k
512/1024/2048, and decode widths 1–8. Both prefill and decode return BF16;
optional LSE is FP32 in natural-log units. Empty selections produce zero
output and negative-infinite LSE. Negative slots inside a visible prefix are
masked. Omitting lengths inspects the full selected-slot width.

The pinned FlashInfer 0.7.4 provides the Prims-TS sparse MLA wrapper. Select
`solution="flashinfer_prims"` in the kernel API, or set
`TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_PREFILL=flashinfer_prims_dsa_prefill`
and `TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_DECODE=flashinfer_prims_dsa_decode`
for serving. TRTLLM keeps its higher default priority, and also returns the
LSE that decode context parallelism merges. The indexer is unchanged.

The upstream plan owns PDL scheduling. This adapter requires PDL enabled and
rejects an explicit disable request. The caller prepares Q and the selected
indices. `k_scale` multiplies the logit scale, as in the existing D576 facade;
native MLA value storage stays at unit scale.

Plans bucket request capacity to powers of two. Live rows and lengths remain
runtime inputs. Scratch is separate per CUDA stream. Warm the geometry and
row count on the capture stream before capture, inside the normal runtime
warmup. Use `tokenspeed_kernel.workspace.capture_session(graph)` when capturing
standalone calls. Captured plans live with their graph owner. Graphs sharing
a plan must replay in order; concurrent streams need their own warmed plans.

The adapter tests check both solutions against an FP32 reference. From the
repo root:

```bash
python -m pytest tokenspeed-kernel/test/nvidia/ops/test_dsa_flashinfer_prims.py
```

## Speculative verify width

On NVIDIA the FP8 index-K decode path supports one through eight query rows
per request; the gfx950 Gluon scorers and sparse MLA decode stop at six.
Eight rows cover DSpark's seven draft tokens plus the bonus token. DeepGEMM
scores each row separately. The row at offset `j` can select only the first
`seq_lens[request] - q_len_per_req + 1 + j` cache positions. The FlashInfer
RoPE attention core and portable Triton core consume those selected rows.
They do not attend to later draft positions.

GPU tests compare seven- and eight-row verification with independent
single-row calls. They cover short prefixes, page boundaries, sparse selection,
and CUDA Graph replay.

## DCP local candidate selection

`deep_gemm_dsa_index_candidates` scores compact owned Index-K pages. Its
local top-k uses a length-aware selector with the original compact lengths,
so selection excludes the unused logits tail. Empty shards keep length zero
for selection even though DeepGEMM's scoring scheduler needs a nonzero dummy
length. Selectors are tried in this order:

- On Hopper, the in-tree CuTe DSL DeepSelect selector serves `topk <= 2048`
  on CUDA FP32 matrices with unit column stride, a 16-byte aligned base, and
  rows padded to four elements. The first eager call compiles every cluster
  variant of its survivor capacity before CUDA-graph capture; later batch
  shapes use those compiled variants.
- Otherwise, including on Blackwell, the CUDA `persistent_topk` ragged
  selector serves `topk` 512, 1024 or 2048 when the logits width is at
  least `topk`. It needs the same aligned FP32 rows and reads them in place:
  DeepGEMM's padded logits rows are widened rather than copied. The kernel
  pads short rows with `-1`; gathering drops those and `-inf` candidates.
- Unsupported layouts or top-k sizes, tables narrower than `topk`, and
  installations without either selector retain the existing `torch.topk`
  selection.

Scoring and logits capacity follow the compact page table's width. Decode
keeps the global column count on purpose: page ownership is balanced on a
best-effort basis only, and decode graphs need a static width. That width
still costs more than the DeepGEMM logits allocation. `compact_index_pages`
runs one program per row over a `next_power_of_2(columns)`-lane block with a
full-width cumsum (32768 lanes at the 16386-column 1M decode table), and it
zero-fills `[rows, columns]` int32 pages and positions, which the scorer and
the gather then read. DCP decode plans them once per forward.

A prefill runs eagerly, so it can plan narrower pages instead:
`plan_dsa_index_candidates(columns=)` compacts each row into its first
`columns` owned pages with a bounded kernel that walks the table 1024 columns
at a time (one binary for every table and output width). The DeepGEMM
leaf's logits shrink to `columns * page_size` scores per row, so a logits
budget fits proportionally more rows per tile. `columns` must bound every
row's owned pages; the runtime derives it on the host from the page table
(`max_owned_index_pages`), identically on every rank. A row past it still
stays in bounds: it keeps its first `columns` pages, its length counts only
their tokens, and the plan's `overflow` reports the pages it left out.
`dsa_index_candidates_accepts_pages` tells whether the selected leaf scores
planned pages at all; a leaf that does not compacts the whole table on every
call, so its tiles must keep the table's width.

Length-aware selection masks only the valid prefix with a device-sized grid
(about eight programs per SM) whose programs stride over each row's length
1024 scores at a time; DeepSelect's returned values are reused. The
full-width fallback still initializes the entire logits tail, one 256-score
block per program. Every row offset in these kernels is 64-bit: strides fit
in int32, but past 2048 rows of a 1M-wide table their products do not. The
runtime also keeps one tile below 2^31 logits elements, because the
persistent top-k and the portable scorer offset rows in 32-bit arithmetic.
The mask preserves mandatory
global windows as `+inf`; do not apply the ordinary decode non-finite cleanup
after those markings. Gathering bounds every selected offset before reading
positions or logits, then emits interleaved int32 position/FP32-score-bit views
that runtime can exchange without repacking. Tie order remains unspecified,
and gathering drops candidates scoring `-inf`. Attention-core selection and
cache ownership are unchanged.

Runtime DCP merges every rank's gathered candidates with
`dsa_merge_candidates`, and every rank must select the same ones from the same
records. `triton_dsa_merge_candidates` takes a global `torch.topk`; its gather
kernel processes selected entries in bounded blocks, so the block size does not
restrict `topk`. On NVIDIA, `cuda_dsa_merge_candidates` (topk 512, 1024 or 2048)
finds the k-th largest score with the CUDA persistent-radix `persistent_topk`,
whose atomics pick among tied scores in arrival order, and then keeps every
candidate above that score and the first tied ones, in candidate order.

When a rank needs only its own share of that selection as local cache slots,
`dsa_select_owned_candidates` takes the ranks' gathered FP32 score planes
(`[degree, rows, topk]`, which a declaring `dsa_index_candidates` leaf writes
straight into a collective's send buffer through `scores_out`) and its own
candidate positions. Every rank finds the same k-th largest score and tie
quota from the same planes, keeps its own candidates above the score and its
share of the first tied ones (ranks in order, then candidate order), and
writes `local_page_table[request, position // page_size] * page_size +
position % page_size` in candidate order, padded with -1, with the count per
row. That is bit for bit `cuda_dsa_merge_candidates`' selection compacted to
the rank's slots, without exchanging positions; `triton_dsa_merge_candidates`
selects the same candidates in score order. A score plane reads an invalid
candidate off its score, so `scores_out` holds -inf for every -1 offset.
Only gfx950 registers it, as one launch over the gathered planes:
`dsa_select_owned_candidates_supported` accepts a power-of-two rank count, a
power-of-two topk of at least 512, at most 16384 gathered scores per row and
rank chunks within 32-bit offsets, and refuses other platforms. A KVP decode
whose sizes it refuses merges the candidates instead.

## Materialized Triton row top-k

`triton_topk_from_logits(logits, topk, seq_lens=..., enable_pdl=...)` selects
FP32 rows with descending scores and smaller column ids first on ties.
`seq_lens` is an int32 or int64 vector on the scores' device, clamped per row
to `[0, width]`; explicit `None` selects the full row. Scores and lengths may
be strided. Invalid scores inside the visible prefix still use `-inf` and
produce `-1` output padding. Entries beyond the prefix are never read and may
be uninitialized.

The sorting and radix implementations both bound input reads by these device
lengths. Radix histogram reduction excludes unwritten tiles and selects at
most `min(topk, seq_lens[row])` entries, including empty and short rows.
CUDA Graph replay may change the lengths without changing allocation or launch
capacity. QSA passes its complete compressed-block counts to both CUDA and
Triton selection, so its scorer writes only valid prefixes.

## Persistent CUDA row top-k

`persistent_topk` selects unsorted indices for `k` of 512, 1024, or 2048.
It reads only the visible prefix, applies causal lengths for grouped queries,
and pads short rows with `-1`. Equal scores may select any distinct tied indices.
Its ordered keys rank `-0.0` below `+0.0`; it does not promise lowest-index tie
selection or declare `batch_invariant`. The lowest-index tie contract in
`docs/design/numerics.md` applies to leaves selected with `batch_invariant=True`.
NaNs in the visible prefix are unsupported: value selection is unspecified,
but output indices and writes remain in bounds. The unread suffix may contain
NaNs. Empty or unmatched refinement histograms never reuse stale thresholds.

The register, streaming, and cluster implementations share a coarse FP16
histogram followed by exact FP32 selection. If the threshold bucket exceeds
the 2048-entry candidate buffer, additional FP32 radix passes narrow it before
collection. Refinement skips the leading bits fixed by the coarse bounds and
reuses the existing histogram storage, without increasing shared memory. It stops
when candidates fit or all remaining keys are identical. Truncation is safe only
in the latter case. Ordered integer bounds preserve nearest-even FP16 bucket
boundaries, including negative midpoints, signed zero, and infinities. Candidates
retain their integer keys through tie selection so subnormal scores remain
distinct under CUDA fast math. Cluster ranks reduce every refinement histogram
together before collecting candidates. Equal reduced histograms and counts keep
every rank's refinement rounds and cluster barriers in sync.

## Index-K plane formats

`dsa_prefill_topk` and `dsa_decode_topk` read the storage of the index-key
plane off its dtype and pass it to selection as the `index_k_format` and
`index_k_layout` traits; a top-k leaf declares the planes it scores and
selection never hands it another one. One layout per dtype, and the facades
never convert a plane:

| dtype | `index_k_format` | `index_k_layout` | row |
| --- | --- | --- | --- |
| `uint8` | `fp8_scaled` | `packed` | `[slots, head_dim + 4 * head_dim / 128]`: FP8 E4M3 keys followed by one four-byte scale word per 128 elements |
| `uint8` | `fp8_scaled` | `page_planar` | any other uint8 shape: per-page planes of keys and scales, the outer page stride possibly padded |
| `bfloat16` | `bf16` | `packed` | `[slots, head_dim]`: the keys as the indexer produced them, no scale plane |

An index-K plane can be a view into a shared cache arena. Both its key view
and its scale view must preserve the plane's storage offset. The packed FP8
row above is the plane's tensor shape; in memory each page stores the key
bytes of all its slots first, then their FP32 scales.

The in-tree DeepGEMM, Triton, and Gluon leaves score `fp8_scaled` planes.
The four-byte scale word is the fp32 scale on sm90 and, on Blackwell, that
scale rounded up to a power of two as four equal UE8M0 bytes
(`kvcache/index_k_scale.py`): DeepGEMM 2.8.2's sm100 MQA logits read it as
the MX scales of the row's four 32-element groups, and every Blackwell
writer and reader of the plane uses that encoding. A
leaf scoring the checkpoint's bf16 keys registers `index_k_format={"bf16"}`
and `index_k_layout={"packed"}`, so a bf16 plane selects it and nothing else.
A leaf that must reproduce an RL trainer's selection order also declares the
`batch_invariant` and `forced_initial_local` features; the gfx950 ones below
do not. A plane of any other dtype is a `TypeError`.

On gfx950, `gluon_dsa_decode_topk_bf16_gfx950` and
`gluon_dsa_prefill_topk_bf16_gfx950` score a bf16 plane with BF16 queries
(32 or 64 heads, `head_dim` 128, page size 64, top-k 512/1024/2048). They
declare only the `bf16`/`packed` traits: no `batch_invariant` (their radix
selection does not promise lowest-index ties), no `forced_initial_local`, and
no `index_k_workspace_rows`. They serve the plane path with
`batch_invariant=False`; `plan_dsa_topk` and workspace-row prefill do not
select them.

`dsa_prefill_topk` also takes the index keys as rows already in
workspace-row order instead of a plane (the query-context-parallel history
gather over page-sharded caches assembles them): `index_k_fp8` +
`index_k_scale` are the rows of an `fp8_scaled` plane (`[workspace_rows,
head_dim]` uint8 or float8_e4m3fn, `[workspace_rows, head_dim / 128]` fp32),
`index_k_bf16` the rows of a `bf16` one (`[workspace_rows, head_dim]` bf16),
each one row per entry of `kv_workspace_slots` and selecting with that
`index_k_format` and `index_k_layout="packed"`, never together and never with
`index_k_cache`; a call with neither a plane nor rows is a `ValueError`.
Rows additionally require the `index_k_workspace_rows` feature
(`dsa.INDEX_K_WORKSPACE_ROWS_FEATURE`): a leaf declares it exactly when its
launcher takes the row keywords for its format (DeepGEMM does, for the FP8
pair; a bf16 leaf declares it and takes the `index_k_bf16` keyword), the
facade hands the keywords to declaring leaves only, and a leaf that only
reads planes -- the portable Triton leaf, the Gluon wrappers -- is never
selected for rows, not by ranking and not by a kernel override (an override
skips traits but not required features). The failure is a
`NoKernelFoundError` at selection; a host whose sharded prefill hands
rows probes that selection at construction with
`dsa.select_dsa_prefill_topk_for_rows(index_k_format=, ...)`, which makes a
platform without a declaring leaf a startup error.

A `dsa_decode_topk` leaf bounds every query row itself: row `j` of a request
scored with `q_len_per_req` rows (spec verify, a multi-depth draft's k-row
window) selects over the first `seq_lens[req] - (q_len_per_req - 1) + j`
positions, derived from `seq_lens`. The `seq_lens_2d` rows the facade hands
every leaf (`[tokens, 1]`, each carrying the request's full length) are the
scoring extent the `plan` was built from, not per-row bounds; a leaf that read
them as bounds would let a verify or draft row select its window's later
rows, and a sparse core that trusts the selection for causality (`kv_seq_lens`
is optional on `dsa_decode`) would attend them.

`candidate_lens_cpu` (the CPU mirror of each prefill token's candidate count)
goes to every selected leaf registered with the `candidate_lens_cpu` feature
(`dsa.CANDIDATE_LENS_CPU_FEATURE`) and to no other: a leaf that can size its
launches from it declares the feature alongside the keyword, and the facade
reads the registration rather than probing call signatures, so a
`*args, **kwargs` wrapper never receives a keyword its launcher cannot take.

`row_starts_cpu` optionally supplies an int32 or int64 CPU mirror of each query's
inclusive workspace-row start, shape `[tokens]`. A strided mirror is valid.
Together with `candidate_lens_cpu`, it lets a leaf plan groups of queries
sharing a history without reading metadata back from the device. The caller
must provide the current invocation's values in the same workspace coordinates
as `row_starts`, including any slice or group rebase. The facade checks shape,
device, and dtype; it does not compare values against device metadata.
A stale mirror violates the contract and can produce incorrect selection.

`None` supplies no mirror and preserves existing selection. A supplied mirror
requires `ROW_STARTS_CPU_FEATURE` (`"row_starts_cpu"`) and reaches the selected
leaf unchanged. Ordinary selection, explicit overrides, and saved plans reject
leaves without the feature instead of dropping the argument. A declaring leaf
must accept the keyword and support its omission. No in-tree production leaf
currently declares this feature; it is an extension contract for registered
providers, not a standalone scoring optimization.

## Slot order of the sparse cores

`dsa_decode` and `dsa_prefill` take a required `slot_order` in
`SLOT_ORDERS = ("selection", "sorted")`, passed to selection as the
`slot_order` trait: `selection` reduces a token's selected slots in the order
the top-k leaf emitted them and is what every core does by default (a core
need not declare the trait); `sorted` reduces them in ascending slot order,
so the reduction is batch-invariant whenever the selected set is, and is
served only by cores declaring `slot_order={"sorted", ...}`, which receive
the choice as the `slot_order` keyword. Asking a silent core for `sorted`
is a `ValueError`, not a silent fallback.

## Fused decode top-k (`cute_dsl_dsa_decode_topk`)

On SM100-SM103 the `cute_dsl` leaf runs a decode step's indexer tail in two
PDL-chained launches (`thirdparty/cute_dsl/k3_decode/dsa/indexer.py`) after the
shared query quantization: a persistent tcgen05 scorer and a one-CTA-per-row
select. It replaces the DeepGEMM leaf's block-table expansion, paged MQA logits,
non-finite scrub, radix top-k and slot mapping, and ignores the `dsa_plan`.

- Logits are bit-identical to `deep_gemm.fp8_paged_mqa_logits` on the same FP8
  query and FP32 weights: the same FP8 MMA (K 128 in four K 32 steps, FP32
  accumulator, keys as operand A) and DeepGEMM's FP32 head sum (`x + |x|`, two
  FMA chains over the head pairs, their sum halved, times the key's scale), with
  NaN and `+inf` stored as `-inf` as the scrub would. They live in a
  request-compact FP32 scratch no larger than DeepGEMM's `[tokens, block-table
  capacity]` output.
- Selection is exact over FP32 order keys (`-0` ranks as `+0`): a row's top-k is
  the head of the stable descending sort of its causal window, so ties at the
  threshold go to the lowest positions (the `batch_invariant` contract), and the
  slots come out in ascending position, which serves both `slot_order` values.
  A row of at most `topk` keys takes all of them; a request whose rows all fit
  is not scored. Rows whose request length leaves no keys come out empty.
- Rows, requests, pages and the block-table width are runtime values: one
  compile per `q_len_per_req`. At most 4096 requests per call.
- The select never releases its dependents early: trtllm-gen sparse attention
  reads the counts before its PDL wait.
- It also takes queries quantized ahead: contiguous E4M3 queries with unit
  scales (`q_scales=None`) and the FP32 weights that carry their scales and
  the score scale (`softmax_scale=1`), which it scores without its own
  quantization launch.

The leaf registers below every other `dsa_decode_topk` leaf, so only
`solution="cute_dsl"` selects it. Kimi-K3.1 pins it where it is registered;
other models with the same indexer geometry keep their leaf.

A Kimi-K3.1 decode round quantizes those queries in the launch that writes
its index keys: `index_k_layernorm_fp8_scatter_and_quantize_query`
(`_triton/topk.py`) runs, per row, the row functions of
`index_k_layernorm_fp8_scatter` (one warp, so the key's LayerNorm sums in the
same order) and of `quantize_index_query_weights`, so the plane's bytes and
the query and weights are bit-identical to the two separate launches. Mixed
rounds, prefill, and KV-parallel decode keep the separate write; decode rounds
of the K3 decode chain run the fused decode front below instead.

## Fused decode front (`cute_dsl_dsa_decode_front`)

On SM100-SM103 a Kimi-K3.1 TP8 decode round of the K3 decode chain runs, after
its packed input projection, one cluster launch
(`thirdparty/cute_dsl/k3_decode/dsa/front.py`) in place of three:
`rmsnorm_fused_parallel` (q_a into `q_norm`, kv_a in place), the stacked
[q_b; wq_b] GEMM over `q_norm`, and
`index_k_layernorm_fp8_scatter_and_quantize_query`. It is the
`dsa_decode_front` operator (`solution="cute_dsl"`; traits q_lora_rank 1536,
kv_lora_rank 512, 2304 q_b rows, 32 index heads of 128, 64-slot packed
`fp8_scaled` planes) and serves 1-64 rows (`decode_front_rows_supported`).
Kimi-K3.1 takes it up to 32 rows: on GB300 it saves about 2 us per DSA layer
at 8-32 rows, while at 64 rows the stacked GEMM path is faster.

- Grid (4, 32), clusters of 4, one CTA per SM. Cluster `h` owns index head `h`
  (128 wq_b rows) and q_b rows `[72 h, 72 h + 72)`; CTA `p` holds K columns
  `[384 p, 384 p + 384)` of those 200 rows. It issues its 150 KB of weights in
  six 64-column blocks (cp.async, L2 evict_first) before the PDL wait, so the
  weight stream starts under the input projection's tail, and the MMAs of a
  block start as it lands.
- After the wait, eight warps load the rows' q_a quarter. Each CTA sends its
  peers (DSMEM bulk copies) one whole warp sum and 16 thread chains of the
  RMSNorm per row, from which every CTA rebuilds `rmsnorm_fused_parallel`'s
  exact reduction tree (an FMA chain per 8 columns, a butterfly per 256, the six
  warp sums as `((w0 + w4) + w2) + ((w1 + w5) + w3)`, `-use_fast_math`
  arithmetic), normalizes its quarter in place and runs BF16 `mma.sync` with FP32
  accumulators. The FP32 partials overwrite the weight buffer; after a cluster
  barrier the owner of a row adds the four K quarters in rank order, rounds to
  BF16, writes the projection and quantizes the head as
  `quantize_index_query_weights` does.
- A ninth warp writes token `4 h + p`'s index key with the Triton write's
  instruction sequence and normalizes its kv_a row in place.

Numerics: `q_norm`, the normalized latent, the plane bytes and the quantized
query (of the front's own BF16 projection) are bit-identical to the separate
launches. Only the projection's K summation order differs from a GEMM
library's, so a projected value may differ from the unfused GEMM's by one BF16
step, and its FP8 query and scale follow it. Rows are a runtime value: one
compile per 16-row tile and slot / LayerNorm dtype.

Kimi-K3.1 selects the front at construction only with the fused decode top-k
(`index_k_write_quantizes_query`) and takes it for decode rounds of the decode
chain without KV placement or a breakable capture; the front runs inside the
layer's eager break, and `forward_dsa_core` takes its outputs as
`written_index_query`. Prefill, mixed and KV-parallel rounds, the non-chain
forward and bitwise numerics keep the separate launches.

## Row top-k selection in CuTe DSL (`_cute_dsl/deep_select.py`)

`deepselect_topk(scores, ends, topk, capacity=..., cluster_size=...)` selects
the `topk` largest entries of every FP32 row and returns their unsorted
column indices and values. It is an in-tree CuTe DSL rendition of the
DeepSeek DeepSelect algorithm for Hopper and SM120, where the upstream package
ships no cubin; the V4.1 indexer uses it on sm90 and SM120 for both row
selection and block-maxima selection, and the V3.2 DeepGEMM leaves use it on
SM120 (see "DSA indexers on SM120" below).

Contract:

- `scores` is CUDA FP32 `[rows, width]` with unit column stride, a row
  stride that is a multiple of 4 elements, and a 16-byte aligned base;
  `ends` is int32 `[rows]` and bounds each row (clamped to `[0, width]`).
- `capacity` is the compiled survivor capacity (512, 1024, or 2048) and
  bounds `topk`; `capacity_for` gives the smallest one that serves a `topk`.
- A row with `ends[r] <= topk` yields `0 .. ends[r]-1` then `-1` slots
  scoring `-inf`. Otherwise every slot is a distinct index below `ends[r]`.
  Ties at the k-th value break arbitrarily but deterministically, so `-inf`
  masking may be selected when fewer than `topk` finite entries exist;
  consumers filter by value. NaN entries are never selected and leave `-1`.
- `cluster_size` in `{1, 2, 4, 8}` splits a row across a thread-block
  cluster (non-leader CTAs ship their survivors to the leader over
  distributed shared memory). `choose_cluster_size` picks it: rows of at
  least 32K entries, and only while every cluster stays resident (about 60%
  of the SMs for 4- and 8-CTA clusters, 80% for pairs; on SM120, where a CTA
  fills an SM, 85% and 95%). Every configuration a call may pick must be
  compiled with `warmup` before CUDA-graph capture. Rows, width and top-k are
  runtime arguments: only the capacity and cluster size select a binary.

Algorithm per CTA: an 8-bit radix select over order-preserving keys selects
the first 8192 entries (the row's in-order tail of up to 4096 entries plus
the first pseudo-randomly ordered 512-entry segments) exactly and sets the
running threshold; the remaining segments stream through a three-stage
`cp.async.bulk` ring, and the CTA appends only entries above the threshold
as `(index, value)` pairs; once 4032 candidates accumulate, and once more at
the end, a radix select over survivors plus candidates re-selects `k` pairs
and raises the threshold. Per-pass histograms send non-matching keys to a
sink slot so the passes stay branch-free; one warp locates the pivot bucket
while the others wait, since the search is a latency chain.

An initial window with fewer than `k` real entries keeps a negative-infinite
threshold until reconstruction. Its local minimum is not a valid k-th value:
lower scores from later segments may still be needed to fill the result.
Regression tests also exercise a compact single-CTA geometry to cover this
invariant when changing the tail and round sizes.

The kernel above needs 207 KB (capacity 512) to 232 KB (capacity 2048) of
shared memory, and SM120 allows 99 KiB per block. The same code runs there in
a compact profile selected at import from the platform: 256 threads (rounds of
4096 entries, whose in-order tail is the row's last full round), a two-stage
ring, and a 3072-pair candidate buffer. A round's hits are appended in two
groups of warps, and a group that would overflow the buffer first triggers a
compaction, so the buffer only has to hold half a round (this is also why
compaction runs from 1024 candidates instead of 4032). That is 93 KB at
capacity 2048 and leaves the selected entries unchanged; the correctness tests
run unchanged on both profiles. At capacity 2048 the buffer gathers one peer,
so clusters are limited to pairs (quads at 1024 and below). An RTX PRO 6000
selects 2048 of one 4K row in 4.2 us and of one 128K row in 43 us (pair), against
41 and 198 us for the Triton radix select.

Each geometry is a `Profile` (`WIDE`, `COMPACT`, `DENSE`) passed to the
compiled selector. On Hopper, `choose_profile` switches launches of more than
three waves of single-CTA, capacity-512 rows (V4.1's prefill tiles of 512
query rows) to `DENSE`: the compact CTA with a 512-candidate threshold in four
insert groups, 53 KB, so four CTAs share an SM and one CTA's radix selects
overlap the others' scans. On an H200, 512 rows of 55K entries take 48 us
instead of 72 us; below three waves, and at capacities 1024 and 2048, `WIDE`
stays faster.

## DSA indexers on SM120

DeepGEMM's SM120 MQA-logits kernels serve both indexers; what differs is the
index-key row format and the selector that follows.

- **V3.2 `dsa_*_topk` / `kpool_prefill_topk`.** The DeepGEMM leaves are offered
  on SM120 by builds that report SM120 kernels (`deepgemm_supports_sm120`) and
  outrank the Triton leaves. Prefill selects with DeepSelect (1.3-1.9x faster
  than the Triton radix select it replaces; the TRT-LLM prefill top-k has no
  SM120 image). Decode keeps the TRT-LLM CuTe cluster runner, which is as fast
  or faster up to a cliff where its clusters stop fitting (rows x clusters over
  the SMs) and it falls back to a non-cluster kernel; DeepSelect takes over past
  it (`_use_deepselect_decode_topk`: 32K+ entries and 96+ rows, or 64K+ entries
  and 48+ rows; 2.1-2.7x faster on 128 rows of 64K-128K). Both selectors return
  exact top-k sets, so the choice only affects speed.
  Tiny prefill chunks are bound by the host: the GPU work of a 128-token chunk
  is ~40 us, and the leaf used to spend ~350 us issuing about 100 framework ops
  around it (277 vs 144 us for the Triton leaf). On SM120 `dsa_prefill_prepare`
  (`_triton/prefill_prepare.py`) does the query quantization, the weight
  folding, the candidate counts and the key gather in one launch, bit-identical
  to the framework ops it replaces (`test_dsa_prefill_prepare_sm120.py`; other
  platforms keep the ops because the quantizer they select is not checked
  against it), and DeepSelect reports workspace rows itself (`index_base`, the
  row start added to each selected column; `-1` padding stays). Host time per
  call drops from 360 to 118-124 us at 1-1024 tokens; the leaf beats the
  Triton leaf at every chunk size (back-to-back eager calls, 1-512 tokens
  1.35-6.0x, 1024 tokens 21x, 2K-8K tokens with prefixes 54-98x;
  `scripts/sm120_dsa_vs_tokenspeed.py` in DeepGEMM). The launch rule is "one
  path": no chunk-size rule exists or is needed.
  The two launches left around `dsa_prefill_prepare` are trimmed of host work
  without changing a bit (`scripts/sm120_bench_host_dsa.py` in DeepGEMM, 128
  tokens, 64 heads): `fp8_mqa_logits` finds its kernel by the template integers
  instead of hashing the generated source on every call (DeepGEMM
  `kernel_lookup.hpp`) and returns its view with one `as_strided` (8.6 -> 5.6 us
  per call); the leaf does not slice or copy a tile that covers the whole chunk,
  and `deepselect_local_topk` launches the whole `[rows, width]` tensors, skips
  the platform query for rows too narrow to split across a cluster, and
  validates once (17.2 -> 9.1 us). The leaf's host time falls from 116 to 87 us.
  What is left of DeepSelect's 9 us is the TVM-FFI call (~3.5 us, one DLPack
  conversion per tensor); the `values` the kernel fills although this caller
  discards them go to one 8 MB buffer per device (`values_sink`, requests of at
  most 1024 x 2048 elements; its contents are undefined) instead of a fresh
  allocation, and `dsa_prefill_prepare` launches with positional arguments (the
  Triton launcher spends host time on each keyword): leaf 88.6 -> 86.2 us. What
  is left in the leaf is mostly a Python floor: the Triton launch (~14 us), the
  allocator calls (1.9 us each) and `nan_to_num_` (4.6 us).
- **V4.1 `dsv41_index_topk`.** SM120 stores the checkpoint's 68-byte rows
  (`cache_format="v41"`: 64 bytes of E2M1 pairs, then one UE8M0 word with the
  four 32-element scales, page-planar). One leaf, `deep_gemm_sm120_dsv41_index_topk`
  (window 12.0-12.9, registered only by builds with SM120 kernels), scores
  them with DeepGEMM's block-scaled SM120 MQA kernels and selects with
  DeepSelect: the paged kernel for Full passes, the contiguous one for one
  request's prefill chunk (a zero-stride table), and the sparse paged kernel
  for Reindex passes over long histories. Queries are packed like the keys and
  the tensor core applies both scales, so Full logits are FP32 sums of exact
  products and the selected sets match an exact reference; the sparse kernel
  writes BF16 logits, so Reindex picks may swap within one BF16 rounding of the
  k-th score. The sm100 packed leaf (`deep_gemm_dsv41_index_topk`) and the
  upstream DeepSelect leaves stay on SM100/SM103, since that package does not
  fit SM120's shared memory. The same leaf scores the 132-byte FP8 `index_v4`
  rows (the `v4` cache format, not selected on SM120) like Hopper does.
  Measured on an RTX PRO 6000 (32 heads, top-k 512, 2048 candidate blocks, CUDA
  graph, median of 3), Triton time over native time on packed rows:

  | pass | decode, 1-128 requests x 1K-32K rows | chunked prefill, 128-4096 queries x 4K-32K rows |
  |---|---|---|
  | Full | 5.6-16x | 11-46x |
  | Full that sources the candidate pool | 7.7-33x | 22-88x |
  | Reindex over the pool | 2.2-22x | 6.8-22x |

  Every pass wins, so packed rows have no shape rule against the Triton leaf.
  Inside the leaf, a Reindex pass reads only the candidate pool with the sparse
  kernel when the history is at least twice the pool (`_sparse_reindex_wins`,
  one threshold), and otherwise scores the whole history and gathers the pool.
  The sparse kernel gives each CTA an even share of the pool's blocks, gathers
  them with one `cp.async` per lane and overlaps the gather with the MMAs, so
  its time follows the pool: 8 / 32 / 128 requests of 32K rows take 21 / 45 /
  146 us (was 82 / 94 / 252) and a chunk of 128 / 1024 / 4096 queries 43 / 243
  / 912 us (was 140 / 710 / 2770). For the whole leaf (CUDA graph, 2048-block
  pool of 16384 rows) the sparse over the dense time is 0.94-1.9x at twice the
  pool, 1.2-3.2x at four times and 1.7-7x at eight times; between one and two
  pools the dense scorers win by up to 1.3x for 8-32 requests or 512-1024
  queries, hence the threshold. For FP8 rows no pool-only scorer exists on SM120
  (the sparse kernel reads MX rows only), so `fp8_indexer_wins` still keeps long
  FP8 Reindex passes on Triton. TP-sharded index scoring (`index_candidates`)
  still takes FP8 rows only.
## Tensor-core sparse attention on SM120 (`_triton/sparse_mma.py`)

`triton_dsa_mma_decode` and `triton_dsa_mma_prefill` (priority `PERFORMANT`,
window 12.0-12.9) are the SM120 cores for the dense latent cache the runtime
stores (`has_kv_cache=True`, BF16 or E4M3 rows of 512 + 64 channels, page 64,
top-k 512-2051, `kv_lora_rank` 128 or 512, 64-wide RoPE, `return_lse` either
way, `q_len` 1-6 for decode). FlashMLA and the trtllm-gen cores are capped off
SM120. The packed FP8 sparse cache (`has_sparse_kv_cache=True`) has no runtime
user on SM120 (the backend always passes `sparse_kv_cache=None`) and keeps
`triton_dsa_decode` / `triton_dsa_prefill`. The leaves declare
`batch_invariant` and `cuda_graph`, and the `slot_order` trait with both
orders (they reduce the slots as they arrive, so they keep the top-k leaf's
order); they carry no `topk` trait, because a `KernelPlan` leaves `topk`
variable and drops any leaf that restricts it.
A zero RoPE width is the KPool layout of GLM-5.3-Flash (`qk_nope_head_dim` 256,
`kv_lora_rank` 512, 2048 slots plus up to three tail slots, cache rows of 512
channels): the kernel compiles the RoPE gather and score term out, and the
same leaves serve it (29-134x over `triton_dsa_*` at 16 and 64 heads, 1-1024
tokens, 2051 slots; up to 125 TFLOP/s).

Why it is fast: all heads of a token read the same selected rows, so a program
owns a tile of heads of one token and multiplies each gathered tile of rows by
all of them. The portable kernels run one program per (token, head) and
reduce on CUDA cores. Here `S = Q K^T` runs on `mma.sync` (FP8 `m16n8k32` when
query and cache are both E4M3, BF16 `m16n8k16` otherwise) and `O += P V` on
FP16 probabilities for an E4M3 cache (its values are exact in FP16) or BF16
ones, with an FP32 online softmax. One gather of a row serves both products
(the 512 latent channels are both K and V; the 64 RoPE channels only K). The
next tile's loads are issued before the current tile's math: the whole E4M3
tile is prefetched into registers, while a BF16 tile (twice the registers)
prefetches only the next slots and gathers its rows where they are used; a
whole BF16 tile in flight spilled and cost 1.0-1.6x (task 17).

Batch invariance: a token's selection is cut into at most `MAX_CHUNKS` (8)
chunks of whole `BLOCK_N` tiles, a function of the selection width alone
(`num_chunks_for`). Each chunk runs its own online softmax and the chunk states
are folded in order by one helper (`_merge`, explicit `fma`). One program folds
them in registers; when a batch has too few (token, head tile) pairs to fill
the GPU, several programs share a token, each storing the state of every chunk
it ran, and a small second kernel folds all stored states with the same helper
in the same order. A token's row (and LSE) is therefore bitwise the same for any
batch size, head-tile width and split count, as for FlashMLA's unsplit sparse
prefill; `test_rows_do_not_depend_on_the_batch` and
`test_split_count_does_not_change_the_result` guard it, and
`test_bitwise_envelope_plans_the_mma_leaves` the plan. This is the scheme of the
V4 leaf (`dsv4/README.md`).
One path with parameters: `plan_launch(tokens, heads, num_sms)` picks the
head-tile width (16 or 32) and `num_splits`, the number of programs that share
one (token, head tile) and each take a run of chunks (at most one per chunk).
The launch parameters depend on the token count only, so a graph captured per
batch size replays fixed values. Token count, head count, top-k width, strides,
chunk count and split count are runtime arguments (`do_not_specialize`); the
binaries are keyed by tile width and split-or-not, which
`test_batch_size_does_not_recompile` guards.

Numerics match the portable kernels: output BF16 for E4M3 queries (the query
dtype otherwise), `k_scale` folded into the softmax scale, natural-log FP32
LSE, `-1` slots and `topk_lens` masked, all-invalid rows zero with
negative-infinite LSE. Against float32 attention over the stored values the
LSE is exact to 2e-5 absolute, and the output is within one BF16 ulp.

Measured on an RTX PRO 6000 (CUDA graph, 128 heads, top-k 2048, history 16K
per request for decode and 32K for prefill), against `triton_dsa_*`: decode
batch 1/8/32/128 is 39x/76x/97x/129x faster for E4M3 (13.5, 46, 136, 537 us),
prefill chunks 128/512/2048/8192 is 108x/115x/113x/115x (0.48, 1.8, 7.4,
29.5 ms); 16, 32 and 64 heads per GPU gain 27-146x on every bucket. The
tile is within about 4x of the tensor-pipe roofline (E4M3 `QK` at 779 TFLOP/s
and 16-bit `PV` at 404 TFLOP/s, as cuBLAS reaches on this GPU): 136 TFLOP/s
for 128 requests of decode and 158 TFLOP/s for 8192-token prefill (before
batch invariance; see the cost below). Ablating the
`QK` product alone removes 40-45% of the time. Tried and rejected, all slower
on 128 requests of 128 heads (shipped: 540 us): a compiler-pipelined
`tl.range` loop (640-739 us over 4 or 8 warps and 1-3 stages), 16 warps with
a 128-register cap (812 us), `BLOCK_N` of 16 (797 us), and register caps at 8
warps (1547 us at 168, 2045 us at 128; the kernel used 246 registers with no
spills, so a cap forces spilling). `BLOCK_N` of 64 was slower under every cap
tried (2750-3711 us). The CuTe DSL cores below replace it where they are built.
Cost of batch invariance (same 64 buckets, CUDA graph): the chunk states need
a second accumulator, so the 32-head tile now holds 255 registers and spills 34
(E4M3) to 52 (BF16) of them (BF16: 4 since the slot-only prefetch above, which
made BF16 1.24x faster on geomean and up to 1.64x at 32-128 heads; E4M3
unchanged). The kernel is 1.21x slower (geomean) and 1.86x at
worst; against `triton_dsa_*` it is still 22-114x faster on every bucket (72x
geomean; 86x before). E4M3 prefill costs 2-9% (up to 35% for 128-token chunks
of 64-128 heads), BF16 prefill 5-9% at 16 heads and 28-37% at 32-128 heads,
decode of 8-128 requests 0-49% (E4M3) and 0-36% (BF16), and decode of one
request takes 17-24 us instead of 10-14 us (8 chunks bound the programs of one
token; the old split went to 16). Tried: 16 chunks (prefill the same, one
request unchanged, but 1.4-2.2x slower for 8-128 requests of 64-128 heads from
the stored chunk states), 4 chunks (1.32x geomean, 3.6x at worst), and 16 warps
(slower, 58-68 spills at 128 registers). Task 17 also tried, without a gain:
keeping the running accumulator in an L2-resident scratch (no spills, but the
fold traffic made E4M3 13% slower), one flat tile loop with the fold at chunk
ends (more spills), a `tl.range` pipeline (slower), and 16 chunks (0.6-0.7x for
one request, 1.1-1.5x slower for 32-128 requests from the stored states).

### CuTe DSL cores (`_cute_dsl/sparse_mma.py`)

`cute_dsl_dsa_mma_decode` / `cute_dsl_dsa_mma_prefill` (solution `cute_dsl`,
`PERFORMANT + 1`) take the contract, traits and features of the Triton mma
leaves and outrank them on SM120 wherever the CuTe DSL imports. A query and
cache of different dtypes (which the backend never sends) runs the Triton core;
the choice depends on the dtypes only. Design:

* A CTA owns 16 or 32 heads of one token; the selected rows of a tile (64 for
  E4M3, 32 for BF16) are gathered with `cp.async` into a two-stage ring, so one
  tile is in flight while the previous one is multiplied.
* Warps split the output channels: each of four warps per 16-head group
  multiplies a quarter of the 512 latent channels in `O += P V`, so a warp's
  FP32 accumulator is 16 x 128 (one accumulator plus the running fold). V
  fragments come from `ldmatrix.trans`; E4M3 values are converted to FP16
  with `cvt.rn.f16x2.e4m3x2` (exact), BF16 values go to the MMA as loaded.
  The V4 variant also runs a 16-head CTA in 8 warps (`cwarps`; the output
  channels split 8 ways, the score rows between the two warps of a channel
  quarter, bitwise the 4-warp result; `dsv4/README.md`).
* Scores: for E4M3 the query tile sits in shared memory and each warp scores
  16 of the 64 rows over all 576 channels (`ldmatrix` + `m16n8k32`); rows are
  unpadded and XOR-swizzled in 16-byte units, so the CTA fits 99 KiB with no
  bank conflicts. For BF16 a 64-row tile and the query tile do not fit, so each
  warp keeps its quarter of the query channels in registers and the four
  partial score tiles are added in a fixed order.
* FP32 online softmax in registers; the probabilities become the PV A
  fragments directly. The chunked fold and the split combine are the Triton
  scheme (chunks by width, ordered fold with explicit `fma`, the same helper in
  both kernels), so rows are bitwise the same for any batch, head tile or
  split.
* Stream-K launch. The grid has one row of blocks per whole token (a CTA per
  head tile, chunks folded in registers) followed by `num_splits` rows per split
  token (each CTA a run of chunks, states stored, folded by the combine
  kernel); the hardware hands CTAs out in grid order, so the short split CTAs
  fill the SMs that the last wave of whole CTAs leaves idle.
  `plan_launch(tokens, heads, num_sms, fp8)` returns `(block_h, num_splits,
  full_tokens)`. A CTA fills an SM, so one CTA more than SMs costs a whole
  second wave (BF16, 32-head programs: 188 take 149 us, 189 take 287 us). The
  base plan splits every token alike: the split (1, 2, 4 or 8 CTAs per token)
  with the fewest chunk times, `waves x chunks per CTA`, taken only if it needs
  1.25x (16-head CTAs) or 1.5x (32-head CTAs) fewer than unsplit; 32-head CTAs
  start once they alone fill the SMs. A stream-K plan (whole tokens first, a
  tail of 1/8-2 waves split 2, 4 or 8 ways) replaces it only if a wave model
  (unsplit CTA 115 / 138 us BF16, 62 / 81 us E4M3 at 16 / 32 heads, +4 us per
  split CTA, +4 us for the combine) puts it 8% ahead. Against the uniform plan
  alone, over 140 decode shapes of 1-192 tokens at 16-128 heads and both
  dtypes: 1.032x geomean (BF16 1.034x, E4M3 1.029x), up to 1.38x, worst 0.97x;
  64 buckets (16/32/64/128 heads, decode 1/8/32/128, prefill 128-8192) 1.017x,
  worst 0.986x, up to 1.30x (64 heads, 128 tokens: 291 -> 216 us BF16). The
  gain is at token counts a little past a whole number of waves, where the old
  plan ran a second wave or split every token. Rows and LSE are bitwise equal
  across plans (`test_cute_rows_do_not_depend_on_a_stream_k_schedule`,
  `test_cute_split_count_and_head_tile_do_not_change_the_result` over every
  `full_tokens`). Whole and split tokens are separated by token, not by head
  tile, because the state store of the first stream-K kernel took one more
  live register and cost the E4M3 core 3-6%; keeping the token-indexed store
  keeps the one-request decode at 20.2 us BF16 / 13.3 us E4M3 (was 20.3 / 13.1).
* Binaries are keyed by dtype, head tile, rank and RoPE width; token count,
  heads, width, strides, chunk and split counts are runtime arguments
  (`test_cute_batch_size_does_not_recompile`). Compilation happens on first
  use, which the CUDA-graph warm-up runs cover.

What bounds the BF16 core (task 24 ablations, 128 heads, 2048-token prefill,
6.1 ms, BF16 CuTe core): removing the whole partial-score exchange (store,
barrier, sum) gives 5.1 ms, every MMA 4.9 ms, the score MMAs alone 4.9 ms, the
PV MMAs alone 5.3 ms, the gathers alone 6.0 ms (no change), gathers + exchange
+ MMAs 2.6 ms. So the exchange is 17%, not the cause of the 48%: the CTA is
bound by a chain per tile (wait, scores, exchange barrier, softmax, PV) that
two warps per scheduler cannot overlap, and by the L2 -> SM gather (4.8 ms
floor with `cp.async`, 3.2-4.0 TB/s). Tried and lost: a bulk copy per row
(`cp.async.bulk` + mbarrier, zero-fill of absent rows by the owner thread) has
a 3.8 ms gather floor but the whole kernel is 1.12x slower (6.85 vs 6.13 ms);
a 1-stage ring with 2 CTAs per SM (V4, 16 heads, 8 warps) is 0.55-0.82x of the
Triton leaf (the 2-stage 8-warp CTA: 0.76-1.10x); 16 chunks
per selection (a CuTe-only chunk count) makes one-request decode 1.3-1.46x
faster (BF16 20.3 -> 14.2 us, E4M3 13.1 -> 9.8 us at 16-32 heads) but costs
0.8-0.9x at 4-64 tokens, where every chunk state is stored, so it cannot be
chosen without following the batch. Task 30 repeated this with a brute-force
plan per shape (block_h x splits x whole tokens) for both chunk counts: 16
chunks are 1.31x (BF16) / 1.23x (E4M3) faster at 1-4 tokens and 0.95x / 0.91x
at 13-64 tokens (worst 0.85x / 0.81x), 1.06x / 1.01x geomean over the 140
shapes. A split CTA costs 7-10 us (state store at the end of its chain plus the
combine; BF16 32 heads: 2 / 4 / 8 splits are 79 / 43 / 25 us against 138 / k)
and the extra states are L2 / DRAM traffic comparable to the gathers at 64
tokens x 128 heads. A persistent CTA that prefetches the next token's query
and first tile has no work to chain at one request (8-16 CTAs) and at most
3.4-5% to gain elsewhere: a launch whose selections are all empty (launch,
query load, store, combine) takes 17 of 441 us (BF16, 128 heads, 128 tokens)
and 8 of 248 us (E4M3); BF16 holds the query in 32 of its 255 registers and
E4M3 stages it in 18-36 KB next to the 99 KiB ring, so there is nowhere to
prefetch it. Keeping chunk states on chip across a run is not bit-exact: the
fold is a left fold, so a CTA that owns chunks 4-7 needs the running state of
chunk 3, and a chain of CTAs through global memory or DSMEM pays one hop per
CTA against the 2 us combine. Prefetching the combine's chunk loads (1-8
states ahead) gained nothing. A 3-stage ring or a key split for BF16
needs the query next to the ring in 99 KiB, which does not fit.
Measured (same 64 buckets, CUDA graph, `bench_dsa_mma_sm120.py`), CuTe against
the Triton core: E4M3 1.91x geomean (1.49-2.34x), BF16 1.16x (1.00-1.42x), no
bucket slower; against the Triton core before task 17 1.92x / 1.44x, against
the one before batch invariance 1.62x / 1.12x (BF16 decode of one request is
20 us, 1.5x the pre-invariance 13-14 us: 8 chunks of 32-row tiles bound its
CTAs). 128 heads: E4M3 decode batch 1/8/32/128 13.0/30.2/80.6/238 us, prefill
128/512/2048/8192 0.24/0.87/3.47/13.7 ms (342 TFLOP/s, 63% of the tensor-pipe
floor); BF16 decode 20.4/45.3/140/421 us, prefill 0.42/1.55/6.13/24.3 ms
(192 TFLOP/s, 48% of the 16-bit floor). Ablation on E4M3 prefill 2048: removing
every MMA saves only 9% and removing the gathers 13%, so the rest is the
per-tile softmax and fragment work of two warps per scheduler; 64-row tiles and
lane-constant swizzled addresses took it from 5.1 to 3.5 ms. Tests: the shared
`test_dsa_mma_sm120.py` cases run for both solutions (float32 reference,
bitwise rows across batches, any width, zero RoPE), plus split and head-tile
invariance, recompile guard, `out=` and cache layouts, and the mixed-dtype
route. The V4 prefill and MLA decode CuTe leaves reuse this kernel class
(`dsv4/_cute_dsl/`, `mla/_cute_dsl/`). The V4 variant can also read the V4 / V4.1
page-planar FP8 / FP4 caches instead of a BF16 workspace: a thread loads its
packed bytes a tile ahead and dequantizes them exactly into the same ring tile
(`packed` formats of `_SparseMma`, `dsv4/README.md`). Still open: the BF16 path at 42-48% of
the 16-bit floor (channel-split partial scores; a register-resident query with
a key split as in E4M3, or a smaller ring, are untried), and decode of one
request, bound by its 8 width chunks (20 us BF16 / 13 us E4M3: 5.3 / 4.6 us
of launch, query and combine, then about 1.9 / 2.2 us per tile of the chain). Sharing gathered rows across
a 2-CTA cluster over DSMEM is ruled out on SM120: DSMEM pulls run at about
33 GB/s per CTA (DeepGEMM `deepgemm-analysis.md` 9.28). Sharing them between
tokens of one CTA is bounded for V4 at 16 heads (`deepgemm-analysis.md` 9.35).

Strided caches. A core that reads `kv_cache` in place through its own page and
token strides declares `STRIDED_KV_CACHE_FEATURE` (`strided_kv_cache`; the
Triton portable and mma cores and both CuTe cores do). Cores that reshape the
cache into flat rows would copy a strided view in full on every call, so a
caller whose cache is such a view requires the feature through
`dsa_decode` / `dsa_prefill(features=...)` and the kernel plan; dots3-note's
compact latent cache does (`Dots3NoteDSABackend.core_features`) instead of
pinning a solution, so SM120 reaches the CuTe cores and other platforms keep a
core that does not copy.
The portable Triton attention implementations support `return_lse=True` for
both dense and packed latent caches. They return `(output, lse)`, with FP32
natural-log LSE shaped `[tokens, heads]`; all-invalid rows produce zero output
and negative-infinite LSE. This permits exact softmax-weighted merging of
context-partitioned sparse attention. Supplying `out` preserves the supplied
output buffer even when returning LSE. Omitting `topk_lens` uses the full padded
slot width, with negative slots still excluded.

DeepGEMM index scoring registers for 16, 32, or 64 index heads. The
16-head case pads queries and weights to its native 32-head ABI with zeros;
caller-provided scoring scales and forced initial/local candidate policies
remain unchanged. Kernel traits exclude other head counts.

DeepGEMM's FP8 logits kernels take no query scale, so
`quantize_index_query_weights` quantizes each (token, head) query to E4M3
with the 1x128 token-group quantizer's arithmetic and folds that scale and
`softmax_scale` into the head weights in one launch, bit-exact with NVIDIA's
`quantize_fp8` followed by `combine_topk_weights`. Before the decode top-k,
`scrub_nonfinite_logits` reads the per-request lengths and derives each
verify row's causal candidate count itself.

FlashMLA sparse prefill (regular BF16 KV) and sparse decode (packed FP8 KV)
also support `return_lse=True`. Both return natural-log LSE `[tokens, heads]`
and normalize empty rows to zero output / negative-infinite LSE for the shared
DCP reduction. `topk_lens` masks excluded columns before dispatch, and supplied
output buffers retain their identity. Decode transposes the vendor's
`[batch, heads, query]` LSE to token-major order. This does not reinterpret
regular BF16 KV as packed FP8 or change its Triton decode selection.

## Runtime backend selection

The runtime selects DSA with `--attention-backend dsa`, or automatically from
the DSA architecture. The same name resolves to `AscendDSABackend` on Ascend
and `DSABackend` on GPU platforms. The Ascend implementation owns its device
metadata and operator adaptation; model projections and indexer selection
parameters remain model-owned. Its current constraints are BF16 KV and index
keys, 128-token kernel pages, target verification of at most eight tokens,
and no draft-model attention. Target verification can still consume draft
candidates. The Ascend backend checks these constraints.

## Sharded Index-K candidates

`dsa_index_candidates` scores a bounded query tile against rank-local Index-K
for prefill and decode. Inputs are a position-preserving page table (`-1` for
absent pages), request IDs, and global causal lengths. Outputs are global logical
offsets and FP32 scores: invalid candidates use `-1`/`-inf`, and forced
initial/local candidates use `+inf`. Cross-rank merging belongs to runtime DCP.
Runtime setup validates a positive power-of-two candidate count when the KVP
group has multiple ranks, using the cache-parallel topology (`kvp_group` /
`kvp_size`). Single-rank selection keeps its existing top-k choices.

DeepGEMM compacts owned, causally visible pages and maps results back to global
offsets, masking padding and handling partial tails and empty shards. Query
quantization and head padding match the unsharded path; portable Triton provides
the same interface. Query tiling bounds scratch memory, and fixed-shape GPU
metadata supports CUDA graph replay without host reads. Runtime
(`select_dsa_topk`) bounds the candidate exchange by the same budget:
consecutive tiles share one all-gather and merge while the gathered records
and merge scores, `degree * topk * 12` bytes per row, fit it, so a long
prefill chunk never exchanges every row at once. Without a budget (DCP
decode by default) every row joins one exchange.

A KVP prefill of at least 1024 rows
merges each row on one rank instead of on every rank. An exchange's rows are
padded with invalid candidates to equal slices, one per rank; an all-to-all
sends each slice's candidates to its owner, which runs the same merge on
them, and two all-gathers return every row's positions and counts. A row's
merge input is unchanged, so its selection is too, up to the order of equal
scores. This exchange holds `topk * 24` bytes per row whatever the degree.
DCP decode keeps the all-gather. Owned-width tiles (see above) are held to
the rows one exchange of the same kind fits, so with both the row-owner merge
and owned-width tiles a 16K chunk
after 200K cached tokens at KVP 8 and a 512 MiB budget scores 4 tiles in 2
exchanges, against 27 tiles in 7 exchanges at the table's width.

Rows that several calls score against the same table, such as every DCP
decode indexer layer of one forward, can share one compaction.
`plan_dsa_index_candidates` selects the leaf `dsa_index_candidates` would
select and compacts the table once when that leaf declares
`INDEX_CANDIDATE_PAGES_FEATURE` (`deep_gemm_dsa_index_candidates` does).
For any other leaf, or for zero rows, it returns `None`. The query, weights
and cache only supply the selection signature and traits. The result is a
`DSAIndexCandidatePages`; `rows(start, end)` views a query tile's rows.
`dsa_index_candidates(..., pages=...)` hands them only to declaring leaves.
It refuses pages planned for another leaf or for a different row or column
count. Planned pages are fixed-shape device tensors derived from the table
and causal lengths, so a captured plan refreshes them on replay. The
DeepGEMM scoring schedule is still built per call.

The portable selected-slot kernel groups query heads into tensor-core tiles
and gathers each latent KV tile for both scoring and value accumulation.
Small grids split the selected keys across programs and combine their FP32
partial outputs using base-2 log-sum-exp weights. The public `return_lse`
result remains FP32 in natural-log units for both split and unsplit launches.
Empty selections produce zero output and negative-infinity LSE. Negative slots
inside the live prefix are ignored; live lengths are clamped to the slot width.
Packed FP8 keys retain a BF16 residual when scoring so dequantization rounding
does not reduce LSE accuracy. FP16 and FP32 dense keys retain the same residual.
Value tiles and probabilities use BF16 with FP32 accumulation.

Under DCP, runtime compacts every selection row before the sparse core.
`compact_owned_slots` (`ops/kvcache/triton_cache_placement.py`) moves the
rank's owned live slots, translated to local slots, to the front of the row
in selection order, fills the rest with `-1`, and returns the owned count,
which runtime passes as `topk_lens`. The portable kernel splits only
`[0, topk_lens)` across its programs, so each rank visits about
`topk / kvp` entries rather than the whole width; masking non-owned slots in
place saved KV reads but not this loop. FlashMLA sparse prefill (BF16 KV)
masks columns at or past `topk_lens` and also passes them as FlashMLA's
`topk_length`, whose kernels stop each row after
`ceil(topk_length / B_TOPK)` blocks, so its work shrinks the same way. Each
rank receives the same owned set in the same order as
before, so `slot_order="sorted"` stays sorted, an empty rank still returns
zero output with negative-infinity LSE, and the cross-rank LSE merge is
unchanged. Only the in-rank split tiling of the portable kernel changes, so
partials can differ from the masked layout at rounding level. A rank's work
follows its owned count, so a row whose selection concentrates on one rank
is bounded by that rank. Compaction is one program per row over the static
width; its grid and output shapes are fixed, so CUDA graphs replay it.

On SM120 the DeepGEMM leaf selects each row's candidates with DeepSelect over
the row's own compact length (the first `lengths` columns; a short row yields
all of them, then `-1`), not `torch.topk` over the padded row. At the logits a
DCP rank produces (top-k 2048, 64 heads, 1/4 of the pages owned) it is faster
than `torch.topk` at every shape (2-8x from 128 rows) and than the TRT-LLM
cluster runner from 128 rows or at 1/4 ownership; the runner is 1.1-1.7x faster
only for full-length rows (no sharding) with up to 32 rows of 16K+ candidates,
which a sharded rank does not see, so there is no rule. The whole leaf over
1-2048 query rows, 16K-128K contexts and 2/4/8 ranks is 1.25-4.7x faster than
the `torch.topk` leaf (geomean about 2) and 3-64x faster than the Triton leaf
(`scripts/sm120_bench_index_candidates.py` in DeepGEMM).

The Triton FP8 indexer skips Q/K scoring for tiles with no causally visible,
owned entries. Empty tiles still write negative-infinite logits, including
when lengths or ownership change during graph replay. Partially valid tiles
keep the per-entry mask and global forced-window policy. This avoids redundant
arithmetic without changing the launch grid, logits capacity, or Top-K scan.

### Partial records written by the core

The head-sharded KVP prefill gathers every rank's query heads, attends the
rank's pages with all of them, and sends each head's output and LSE to the
rank owning the head. Through `dsa_prefill` that takes a relayout of the
gathered heads to `[tokens, ranks * heads]` and a repack of the partials by
`dispatch_dcp_attention_partials` (`dsv4/_triton/dcp.py`).
`dsa_prefill_dcp_records` skips both. It reads the query rank-major,
`[ranks, tokens, heads, dim]`, as an all-gather lands it, and returns the
int32 records `[ranks, tokens, heads, kv_lora_rank / 2 + 1]` that the
all-to-all sends. Each record holds BF16 output pairs, low half first,
followed by the natural-log FP32 LSE bits. The records are bit-identical to
the repacked output of Triton `dsa_prefill(..., return_lse=True)`, including
empty rows (zero output, `-inf`) and NaN.

The op has its own name, `("attention", "dsa_prefill_dcp_records")`, and only
the Triton leaf registers it. A `dsa_prefill` registration would make it a
candidate for ordinary calls. The leaf runs `_dsa_dense_kv_kernel`'s
single-split program over dense KV, with the same jitted body
(`_dsa_dense_kv_attend`) and launch configuration. The token count is a
runtime argument (`do_not_specialize`). The leaf accepts a size only when
`dsa_prefill` would not split the keys either: the launch needs at least
about one program per SM. The records ops pass their sizes (rows, every
rank's heads, the selection width and the dtypes) as selection traits, and
each leaf states its size rule as a `problem_filter` over them, so selection
refuses any other size. `dsa_prefill_dcp_records_supported` and
`dsa_decode_dcp_records_supported` are that selection, which callers make
from host sizes before they gather the query; `dsa_select_owned_candidates`
does the same over its gathered scores' sizes.

`dsa_decode_dcp_records` is the decode counterpart, with the same layouts and
bit-identity to `dispatch_dcp_attention_partials` over
`dsa_decode(..., return_lse=True)`. Only gfx950's dense matrix core
(`gluon_dsa_decode_gfx950`) registers it. Its key-split programs read the
rank-major query, and its split reduction stores each head's output and LSE
straight into the head owner's record. The kernels are the ones `dsa_decode`
runs, with the heads per rank as a compile-time constant: 0 compiles the
token-major indexing unchanged, and a model's local head count gives the
records layout one more binary. The rank stride stays a specialized runtime
argument, because the query's direct-to-LDS copy needs its 16-element
alignment. `dsa_decode_dcp_records_supported` accepts a
size only when that core splits the keys, since only the reduction writes
records. The core splits while one program per row and 16-head block stays
under two waves (512 programs on 256 CUs), so up to 85 rows at 96 heads. A
BF16 query with RoPE never splits, and other platforms are refused.

### Persistent CUDA top-k dependencies

`ragged_decode_topk` needs no workspace and requires an explicit `enable_pdl`.
With PDL, selection waits before reading lengths or scores, including empty and
short rows. Cluster and single-CTA launches both honor the PDL flag.

For non-cluster PDL grids with no more rows than SMs, the launcher selects a
one-block register budget to reduce packing of waiting CTAs. Larger grids keep
the two-block budget. Launch bounds guide register allocation; they are not a
hard limit on resident CTAs. Both variants use the same radix algorithm.

### FlashMLA query padding lifetime

Sparse FlashMLA pads small query head counts to the kernel's supported width.
Prefill and decode padding tensors are call-local: PyTorch's CUDA allocator
reuses released storage with stream ordering, and allocations made during graph
capture belong to the graph's private pool. Do not cache these writable tensors
by shape: variable prefill lengths retain every allocation, and concurrent calls
or independent graphs can overwrite each other's queries. Cross-stream users
must still follow PyTorch's normal tensor synchronization/lifetime rules.
Padding remains an exact copy of the original heads plus zero-filled extra
heads; this changes neither arithmetic nor the supported numerics envelopes.

### FlashInfer sparse query head counts

TRTLLM-GEN does not accept 65–127 query heads. The FlashInfer sparse adapter
pads these queries to 128 heads and returns only the original heads. The
selected KV slots, scales, and FP8/BF16 input values stay unchanged. Supplied
output buffers retain their identity and shape. Padding tensors are call-local
and follow the same stream and graph lifetime rules described above.
An output buffer must use BF16 and reside on the query device, as required by
the underlying FlashInfer operation.

## Ascend fused decode resources

The fused Prolog returns query, index-query and score, or writes them through
an explicit caller-output form. KV and Index-K caches remain caller-owned
persistent state. QA is private operator workspace; auxiliary debug copies are
not part of the production interface. RoPE accepts real positions and cos/sin;
NoPE takes neither input.

`DSAResources` retains the communication window and producer/statistics views.
LSE merge takes those real data tensors and the communication group. Peer
window addresses and shape offsets are resolved inside the operator; the
framework never receives a pointer table. Destroy referencing Graphs and drain
forwards before releasing the resources or their dedicated process group.
