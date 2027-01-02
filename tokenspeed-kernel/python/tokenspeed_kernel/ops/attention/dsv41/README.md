# DeepSeek V4.1 indexer scores

The native Blackwell DeepGEMM indexer writes BF16 logits and passes BF16 rows
through masking, alignment, candidate gathering, and DeepSelect. Head weights
retain their existing precision. Paged scoring uses the caller's query tile;
replicated-cache decode supplies the complete local query batch, including
speculative verify rows. Owner-local history retains its per-request windows.
This design avoids splitting a decode batch solely because its configured
history capacity is large. Each score tensor uses 2 bytes per query-by-history
entry; paged native logits and their cleaned copy can coexist, so peak storage
includes the score matrices, alignment, and selection scratch.
Canonical replicated-cache prefill scores densely: the runtime batches request
windows, and splits a request whose own logits exceed the budget, so one call's
BF16 logits stay within `TOKENSPEED_PREFILL_INDEX_LOGITS_MB` (10 GiB by default,
`index_logit_rows`); scoring only checks that bound. DeepSelect reads the MQA
view's [0, end) using the padded row stride; dense Full, including
candidate-source Full, does not copy a cleaned matrix and sets invalid pages
inside [0, end) to -inf in place (`mask_invalid_pages`). The sparse candidate
scorer already produces BF16 logits.
Kernel warmup uses the same output dtype as execution and compiles both
independent and request-grouped paged scoring before capture.

Invocation-owned index metadata can also carry per-query request IDs. Paged
Full passes the same IDs to schedule construction and scoring, allowing the
native kernel to reuse history across consecutive queries of one request.
Such rows share a page table and have nondecreasing visible lengths. Empty
rows get distinct scheduling labels so they cannot truncate an active request's
history bound. The runtime groups canonical decode rows; dense prefill ignores
request IDs. Free decode windows use independent rows so reordering queries
cannot truncate the history scored for an earlier row.
Request IDs, tables, and lengths remain unchanged while sharing metadata;
graph replay refreshes their captured producers.
`prepare_index_topk` builds that geometry ahead of the scoring call, from the
same table, length and candidate tensors: paged Full's sanitized tables and
schedules, or the native sparse scorer's normalized candidates and schedule,
under the keys `index_topk` looks up. The runtime uses it to move the builds
off a decode layer's index chain.

The paged selection cleaner writes its final aligned score layout directly.
It masks invalid pages and initializes the last live tile's prefetch padding;
wholly future tiles are unspecified. Native token selection consumes this
buffer with exclusive row ends, avoiding another alignment copy. Candidate
block reduction similarly initializes only live blocks and their final aligned
segment, and native selection uses the valid block counts. The full-width
cleaner and generic score-preparation helpers retain their existing contracts.
Paged Full without prepared blocks skips that copy, as dense Full does: it
sets invalid table pages inside [0, end) to -inf in DeepGEMM's own rows
(`mask_invalid_table_pages`) and selects from them at the cleaned copy's
padded width. It keeps the cleaned copy when DeepGEMM's row stride misses
DeepSelect's input alignment. The cleaner remains for prepared blocks.
The mask runs one program per row and 1024-page chunk, so a long row's
pages are checked in parallel rather than by one looping program.

Each native selection tile finishes in one kernel (`finish_write_selection`):
the filter and position sort of `finish_selection`, the output copy and
counts of `write_selection`, and, when the caller passes `SelectionSlots`,
the `global_slots` lookup. A candidate-source pass finishes its row and block
picks in the same launch, on separate programs. Native sparse Reindex skips
the candidate mask: rows whose candidate pool fits the selection width were
not scored, and the kernel takes such a pool whole, as the mask's equal 0.0
scores did; scored rows are read only on [0, end). DeepSelect does not run
its NaN check on rows that short, so their uninitialized logits are never
inspected. Rows, lengths, candidate blocks and slots stay bit-identical to
the separate finish, write and slot passes.

Candidate block maxima remain FP32, with the existing newest-block pinning and
logical-position mapping. Converting BF16 scores to FP32 for this reduction
does not recover precision lost when the producer wrote BF16. Equal BF16
scores may select different valid boundary ties from an FP32-score Top-K.
Correctness checks therefore compare selected score multisets against the
same BF16 input, while model-quality checks must assess the precision change
separately. The Hopper score producer retains FP32 output.

Prefill request-history batching is enabled only for the native Blackwell
MXFP4 indexer with DeepGEMM and DeepSelect. Hopper and portable scorers retain
per-request windows and reserve one packed index history; their internal query
tiling remains responsible for bounding score memory. Cache planning uses the
same capability check as window merging.

Hopper makes one exception (`prefill_paged_index_columns`): requests whose
history spans at most 2048 key columns are merged into one window and scored
through the paged kernel, one table row per query, instead of one dense call
(about ten launches) per request and layer. Each such row re-reads at most
2048 keys, so the paged call stays within the paged score budget; longer
histories keep their dense per-request window. DeepGEMM compiles the paged
schedule kernel per power-of-two batch bound, and the Hopper warmup compiles
every bound up to 32768 rows, so a merged window of any row count does not
compile while serving.
Hopper's query tile (`hopper_index_tile`) bounds FP32 score bytes per launch:
128 MiB of `[tile, capacity]` logits for dense and paged scoring (the paged
logits and their cleaned copy can coexist), and 128 MiB of `[tile, pool]`
scores for a sparse Reindex pass. The
Reindex tile follows the candidate pool (at most 2048 blocks, 16384 columns),
not the page table's history capacity, so a decode graph whose table spans the
configured context scores its whole Reindex verify batch in one launch
instead of one per 32 queries, and its full-history passes in 128-query tiles.
`paged_index_score_bytes` reports that one tile's logits bytes to the cache
recipe, which reserves scratch from it; off Hopper a paged call holds the
whole `[rows, capacity]` BF16 matrix and the function reports that.
Hopper's dense (one-history prefill) Full and Reindex passes write no cleaned
copy of the `[tile, capacity]` logits. Full sets invalid pages inside
`[0, visible)` to -inf in DeepGEMM's rows (`mask_invalid_table_pages`) and
DeepSelect reads them in place when their stride and storage meet its
contract; otherwise the copy stays. Reindex gathers its candidate columns from
the raw rows with `masked_candidate_scores`, which applies the cleaner's mask
(past `visible`, past capacity, invalid page) during the gather and is
bit-identical to `candidate_scores(clean_logits(...))`. After a 128K cached
prefix this removes about 4 ms per 8K-token chunk (61 copies of 75 us).
The dense pass reads the request's history keys through its page-table row with
one launch (`gather_dense_index_fp8`: E4M3 bytes and FP32 scales in logical
order, zeros for a page id outside the cache) and takes the clamped lengths
and starts the scorer needs from one `dense_ranges` launch. Together they cut a
512-row call over an 8K-row history from 890 to 452 us of host time (the
previous form computed slots and gathered with about 30 torch ops).

# DeepSeek V4.1 16-head sparse decode (SM90)
`dsv41_selected_attention_h16` (`deep_gemm_h16.py`, `dsv41.selected_attention_h16`)
runs DeepGEMM's `sm90_sparse_mla_decode_h16` on BF16 queries of exactly 16 heads,
the local head count of an attention-TP=4 rank of the 64-head model. FlashMLA's
sparse decode works on 64 heads per tile and pads those 16 to 64; this kernel
makes the 16 heads the M dimension of `mma.sync.m16n8k16`, so nothing is padded.
It is a separate op: `selected_attention` never selects it, callers choose it
explicitly (server flag `--deepseek-v41-decode-attention-kernel h16`), and it
raises when the build, the arch (exactly sm90) or the cache format cannot serve
the call.
Contract: the SWA and global caches are V4 pages (`uint8 [pages, 64, 584]`: 64
data rows of 576 bytes, 448 E4M3 values and 64 BF16 RoPE values, then 64 scale
rows of 8 bytes with one UE8M0 exponent per 64 E4M3 values; page stride a
multiple of 16 bytes, base 16-byte aligned); slots are `page * 64 + row` with
-1 ignored and `lens` giving the live prefix; one softmax covers the SWA and the
global selection, plus one zero-valued sink logit per head. Query rows may be
strided (a 16-head view of padded queries) and must stay within the FP16 range
because the E4M3 dims are multiplied in FP16. Outputs are BF16 `[T, 16, 512]`;
all-invalid selections return zero; LSE is not returned (the DCP partial path
keeps FlashMLA). Cache page offsets are 64-bit.
A slot on a page at or past the page count of its cache (passed to the kernel as
a runtime argument, the cache's `shape[0]`) is a caller bug: the kernel prints
the slot, its page, the bound and the row, then `__trap()`s. Nothing is clamped
or dropped, because an unchecked id reads outside the allocation and the GPU
faults (Xid 31) with no hint of the cause.
Kernel: one CTA per query row and range of 64-token tiles of its `[SWA | global]`
selection, with four compute warps and one gather warp. The gather warp issues one
bulk copy per live row into a two-stage shared ring (full / empty mbarriers per
stage, slot indices read one tile ahead). For `Q K^T` compute warp w takes tokens
`[16 w, 16 w + 16)` over all 512 dims, and for `P V` it owns dims
`[128 w, 128 w + 128)` of O. The kernel uses FP16 MMAs on the raw E4M3 codes with
the per-(token, 64-dim group) scale applied to the FP32 scores and to P, BF16 MMAs
for the RoPE dims, online softmax, and split-KV partials merged by a second kernel
(`h16_num_splits`: about one CTA per SM, at most 8 splits per row, none from 128
rows on). Tolerance against a float32 reference built from the cache bytes is
0.2-0.5 % of the largest output value.

Fused RoPE (`rope=(positions, query_table, output_table)`, keyword, no default):
the kernel rotates the trailing 64 dims of each query head as it loads the query
into shared memory (forward table; `q` arrives unrotated) and of each output head
as it writes it (inverse table; the unsplit epilogue or the split-combine kernel).
Both are bit-equal to the standalone `rope_inplace` launches they replace: the same
interleaved pairs, FP32 products rounded separately (no FMA), BF16 rounding before
the output rotation. A negative position uses table row 0, a position past the table
traps with a message. Each RoPE thread loads its cosines and sines once, ahead of the
work they follow (a load per head inside the unrolled loops costs more than the
launch it saves). The model takes this path for every decode layer of the main
model (`backend.fuses_decode_rope`); the draft's window attention and all other
modes keep the separate launches. This removes 80 launches from the bs=1 graph.
Test: `test/nvidia/ops/test_attention_dsv41_h16.py::test_fused_rope_is_bit_equal_to_separate_rope`.

# DeepSeek V4.1 16-head sparse prefill (SM90)
`dsv41_selected_prefill_h16` (`deep_gemm_h16_prefill.py`, `dsv41.selected_prefill_h16`)
runs DeepGEMM's `sm90_sparse_mla_prefill_h16` on the prefill workspace path of
`selected_attention` for BF16 queries of exactly 16 heads. FlashMLA's sparse
prefill pads the 16 heads of an attention-TP=4 rank to 64; here the 64 rows of
each WGMMA are four consecutive query tokens times their 16 heads. Like the
decode op it is separate and explicit (server flag
`--deepseek-v41-prefill-attention-kernel h16`) and raises when the build or the
arch (exactly sm90) cannot serve the call.
Contract: `prefill_kv` is the BF16 workspace `[rows, 1, 512]` (or `[rows, 512]`,
16-byte aligned rows), `prefill_indices` the integer `[T, capacity]` workspace
rows of each query with -1 for unused entries, capacity at most 1024; the valid
entries of one query must be distinct (the backend's SWA rows and selected
history rows are). One softmax per query over its rows plus one zero-valued sink
logit per head; output BF16 `[T, 16, 512]`; a query with no valid row returns
zero; no LSE. Query rows may be strided. Row offsets are 64-bit.
An index at or past the row count of `prefill_kv` (a runtime argument, its
`shape[0]`, so a shorter view bounds the indices too) is a caller bug: the
prepass prints the id, the bound, the token and the entry, then `__trap()`s;
nothing is clamped or dropped.
Kernel: a prepass (`sm90_sparse_mla_prefill_union_impl`, one CTA per group of
four tokens) merges the four index lists into one deduplicated union with a
4-bit token mask per row (shared-memory hash table, deterministic token-major
first-occurrence order). The main kernel is persistent over groups with two
consumer warpgroups and one gather warpgroup: Q `[64, 512]` and two 64-row K
stages sit in 128-byte-swizzled shared memory; the gather warpgroup copies live
union rows with 16-byte `cp.async` (full / empty mbarriers) and loads the next
group's Q as soon as the consumers release it. Each consumer warpgroup computes
S for 32 of the 64 keys (`wgmma m64n32k16`), masks the scores by the token bits,
shares row maxima with the other warpgroup, writes BF16 P to shared memory and
accumulates its 256 output dims with `wgmma m64n256k16` (V read as an MN-major
operand of the same K tile). A row that several of the four tokens select is
gathered and multiplied once for all of them, so the cost follows the union size
rather than four list lengths. On H200 (`[T, 128 + 512]` lists, us, against
padded FlashMLA): 1024 rows 49-63 vs 205; 4096 rows 267-474 vs 758; 8192 rows
559-1217 vs 1490, from fully shared to independent selections. Tolerance against
a float32 reference is 0.2-0.4 % of the largest output value.

# Host cost of the per-layer launchers

A prefill attention break launches about ten small operators per layer on the
host thread, so on a small extend (up to about 1K new tokens) the forward is
bound by Python and launch time, not by the GPU. Measured per call on the idle
host (CPU timing of the async launch): one Triton launch of `_swa_rope_insert`
costs 19 us, the registry lookup 2.7 us (`dense_format_signature` is cached),
and the argument checks plus argument preparation about 20 us.

- `_validated.py` keeps the *result* of a successful validation under the
  call's tensor signature (dtype, device, shape, strides) and the non-tensor
  arguments the checks read. `swa_rope_scatter`, `cache_gather` and
  `cache_scatter` use it. A repeated signature pays one dict lookup (about 4 us
  for the key); a signature that fails validation raises on every call and is
  never stored, so a new bad signature still fails explicitly. Operators whose
  checks cost less than building their key (`prefill_indices`, the 16-head
  prefill leaf) validate on every call.
- `cache_gather` and `swa_rope_scatter` accept a contiguous slice of a larger
  buffer as `out`, so the attention break writes the old SWA prefix and the step
  rows straight into their rows of the prefill KV workspace.
