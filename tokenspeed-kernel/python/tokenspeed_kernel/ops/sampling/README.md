# Sampling kernels

## CUDA fused Top-K / Top-P

The multi-block Top-K radix pass publishes each CTA's histogram updates before
thread 0 increments `finished_block_cnt`. Every writer executes a device fence,
then all threads meet at a CTA barrier before that completion notification.
The last CTA can then scan the complete histogram, choose the next bucket and
clear the histogram without racing a late writer. The barrier after the
completion notification only distributes the last-CTA decision within a block;
it cannot order another CTA's earlier writes.

Accurate bucket counts bound both the survivor buffers and the K-element output.
An undercount can incorrectly trigger `len == k` early termination and write more
than K results. In the fused workspace, the last row's index output is adjacent
to the Top-P counters, so this can corrupt a Top-P input pointer even though the
two stages have disjoint workspace regions and correct stream dependencies.
The same synchronization is required for eager execution and graph replay.

`test/nvidia/ops/test_sampling_topk_sync.py` runs the real radix kernel with
delayed global histogram atomics. It checks bucket counts, stable Top-K results
and Top-P counter integrity for uniform and K+1 boundary inputs in both modes.

## Distributed argmax (`cute_dsl.py`)

`distributed_argmax` returns the greedy token of logits left sharded over the
vocabulary of a tensor-parallel group. Each rank reduces its shard to one
`(value, global id)` candidate per row, multicasts it as one 64-bit word
(`[ready flag | id | FP32 value]`) to slot `(row, band, rank)` of a
symmetric-memory buffer on every rank, waits for the group's slots of the
row, clears their flags, and keeps the largest value, lowest id on ties.
Values that never beat -inf (-inf, NaN) do not compete; a row with no
candidate yields 0.

Consecutive calls alternate between two slot bands, selected by a per-rank
`round_id` that each launch reads before any row is exchanged and advances
once after every row is done. A rank can only reuse a band after its peers
have read it, so back-to-back launches need no barrier. Every kernel sharing
one `DistArgmaxState` follows this band order, so their calls may interleave;
the group's ranks must issue them in the same order.

## Fused DSpark Markov step (`markov_argmax_step`)

A greedy DSpark walk proposes block position `k` as the argmax of
`round(base[k - 1] + round(embedding[prev] @ projection.T))`, where `prev` is
the token just proposed for `k - 1` (clamped to the embedding), the bias is
accumulated in FP32 and both roundings go to the logits dtype -- the
unfused path's BF16 GEMM output and BF16 add. `markov_argmax_step` does one
position in one launch and writes the token into the next column of the
caller's token table, so the seven positions of a K3 walk are seven
dependent launches instead of about fifty.

Inside the launch:

* Grid `(shard_rows / 64, ceil(rows / rows_per_cta))`, 256 threads. A CTA
  gathers its rows' latent vectors (one 1 KB row each at rank 512) into
  shared memory with `cp.async`; the row-tile count (8, 16, 32, or 64 rows per
  CTA) is a compile-time specialization.
* Each warp pair owns 16 projection rows and splits the rank dimension in
  two. Lanes load their projection words straight from global memory and
  multiply them by the latents with `mma.m16n8k16` (the projection rows as
  M, the requests as N). Both operands read the same permutation of rank
  columns, so each lane's loads are two contiguous 16-byte words per row.
* The pair adds its halves in FP32, rounds to the dtype, adds the base logit,
  rounds again, and keeps the best `(value, lowest id)` per request as one
  ordered int64 key; the CTA folds its keys into a per-row global key with
  `red.max`.
* The last CTA to finish (a global counter) reads the keys and runs the
  distributed argmax's handshake for every row on the state's slots, then
  resets the keys and the counter for the next launch.

The scratch is allocated and every specialization compiled by
`create_markov_argmax_workspace` before graph capture; each launch leaves the
scratch as it found it, so captured walks replay as is. Against the unfused
path the only difference is the FP32 summation order of the bias, which can
flip a BF16 rounding and so a near-tie. In-shard exact ties go to the lowest
id; `distributed_argmax`'s per-thread scan does not guarantee that.

## Synthetic verify outputs (`write_synthetic_verify_outputs`)

A benchmark run with a synthetic acceptance length `L` replaces each verify
row's outputs: the drafts `candidates[r, 1:L]`, then the target token, zeros
after them, the flat candidate index of each accepted token (`-1` past `L`)
and `L - 1` accepted drafts. The target token is either given per row or read
from the row's target predictions at column `L - 1`, and `L` past the verify
width counts as the width. One Triton program writes one row, so a captured
step pays one launch for the override; the CPU path is the torch reference.

## Suffix decoding (`suffix/`)

Model-free drafts for `--speculative-algorithm SUFFIX`, four ops per round:
`suffix_append_history` (append the round's committed tokens to each
request's history row), `suffix_match_history` (longest earlier occurrence
of the history's suffix, newest on ties, split across programs and reduced
with `atomic_max`), `suffix_propose` (probe the corpus, vote, write the
draft window and plan the ingest) and `suffix_ingest` (copy finished
responses into the corpus ring and index them).

The corpus is a token ring with two hash tables keyed on the last 4 and the
last 2 tokens. Each bucket keeps 8 ways, one per recent document
(`document % 8`), each holding the newest ring position via `atomic_max`.
A probe yields at most 16 candidates; each is verified backwards against
the request, so collisions and overwritten entries drop out. Corpus
candidates of match length at least 2 vote token by token on the draft
(most votes, newest on ties). A chain scores its summed path probability,
every step's winning votes over the first step's voters, as in the
SuffixDecoding paper; the best score wins, the longer match on ties. The
corpus draft replaces the own-history draft only when its match is longer.

Each ingested document is followed by one separator position (`-1`), so no
match or continuation crosses into the next document. `suffix_propose` also
reports each row's real draft count: a corpus chain ends at the first step
no occurrence continues, and an own-history continuation holds the tokens
after the match up to the newest one (the period repeats past it are a
guess). The window slots past it are filler, which adaptive verification
gives no confidence and does not learn from, as vLLM marks them invalid.

Results do not depend on program order: cross-program writes are
`atomic_max` updates, and ring spans and document numbers follow row order
by prefix sums. Every TP rank therefore keeps the same corpus. History row
offsets are int64; the scalar reference in `suffix/reference.py` is the
parity oracle of the kernel tests.

## Block verification from logits (`triton/block_verify_logits.py`)
`block_verify_from_logits` verifies a drafted chain (Sun et al., 2024) straight
from FP32 target and draft logits, for the DSpark block verifier. Three
launches, each request owned by one program wherever the work is not per row:
`_block_verify_row_lse` (`logsumexp(logits / T)` of every target and draft row),
`_block_verify_residual` (prefix ratio `p_i` and residual mass `R_i` per
position) and `_block_verify_finish` (thresholds, accepted length, Gumbel-max
draw from the residual, chain layout). The caller supplies the prefix coins
`[bs, steps]` and the final-draw uniforms `[bs, V]`, so equal uniforms give the
torch verifier's tokens; fp32 reductions may differ in the last bit. Optional
`lengths` verify a request as a block of its first `lengths - 1` drafts (packed
adaptive windows). Offsets into the logits are int64; `N`, `steps`, `V` are the
only compile-time shapes. Tests: `test/ops/test_block_verify_logits.py`.
## DSpark candidate exchange and the verify epilogue
`dspark_block_greedy_step(..., replicas=tp)` writes each row's candidates `tp`
times (`[rows, tp, tiles]`). `DSparkCandidateExchange` (runtime,
`deepseek_v41_dspark_heads.py`) sends that buffer through
`tokenspeed_a2a_lamport`, which gives rank `j` channel shard `j` of every row:
the receiver gets every peer's candidates as `[tp, rows, tiles]`, an all-gather
that preserves every bit. On H200 (4 GPUs, rows 6-96) it takes 3.4-5.6 us per
block step where NCCL's ring all-gather takes 13-14 us. The state is built
collectively before capture; `TOKENSPEED_DSPARK_CANDIDATE_GATHER=nccl` keeps the
NCCL path.
`merge_exact_verify` and `accumulate_accepted_counts` (`triton/verify.py`)
replace the Torch ops after block verification in the Triton full sampling
backend: the exact-match merge with the bonus-token increment (one launch for
the request mask, three merges and the increment) and the accepted-token count
update (one launch for the validity mask, clamp, casts, gather and pool-index
expansion). Both are bit-equal to the Torch formulation
(`test/ops/test_verify_exact_merge.py`).
