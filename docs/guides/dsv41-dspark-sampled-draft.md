# DeepSeek V4.1 DSpark under sampling: coupled draft and block verification

By default the V4.1 DSpark drafter proposes its block greedily (the argmax of
each block step) and the target verifies it by exact match against its own
sample. At temperature 0 that is optimal. At temperature > 0 the target's
sample often differs from the draft's argmax even when the draft distribution
is close to the target's, so many rounds accept only the bonus token.

Two options change this. Both keep the output distribution equal to the
target's.

## Coupled draft: `--dsv41-dspark-coupled-draft`

Each block step draws a Gumbel-max sample of `logit / temperature` with the
same noise stream (request seed and token position) that the verifier's
pool-indexed sampler uses for that position. When the draft and target
distributions are close, the two samples agree, and the exact-match verify
accepts them. The output is still the target's sample, so any proposal is
lossless.

Needs `--sampling-backend triton` or `triton_full` (the samplers that own the
seed and position pools). It combines with `--enable-dsv41-adaptive-dspark`
only on `triton_full` (see [Adaptive DSpark](#adaptive-dspark)).

## Block verification: `--dsv41-dspark-block-verify`

Verifies the drafted block jointly (Sun et al., 2024, "Block verification
accelerates speculative decoding"; the rule vLLM calls
`rejection_sample_method: block`) against the draft distribution `q` the
drafter recorded for the request. It accepts at least as many tokens as the
token-wise test and keeps the target distribution. Implementation:
`python/tokenspeed/runtime/sampling/block_verify.py`.

The verification itself runs as the fused Triton op `sampling/block_verify_logits`
(`tokenspeed_kernel/ops/sampling/triton/block_verify_logits.py`): three
launches (row log-sum-exp of the target and draft rows, prefix ratio and
residual mass per position, then threshold, accepted length, Gumbel-max draw of
the residual token and chain layout per request) in place of about 25
full-vocabulary torch passes. It draws its uniforms with `torch.rand` in the
order the torch verifier does, so a fixed generator state and chunk give the
same tokens, up to fp32 rounding of the reductions.
`TOKENSPEED_DSPARK_BLOCK_VERIFY_FUSED=0` selects the torch verifier;
`TOKENSPEED_DSPARK_BLOCK_VERIFY_FUSED_CHUNK` (default 32) is the number of
requests per fused call (its temporaries are the draft logits only).
Needs `--dsv41-dspark-coupled-draft` (the proposals must be samples of the
recorded `q`) and `--sampling-backend triton_full`, no attention DP, no PD
disaggregation.

The drafter keeps per request slot the base logits of the last drafted block
(`[slots, block, local vocab]` FP32) and a flag saying whether they belong to
the slot's current candidates. Both are part of the drafter's slot-state image
(retraction snapshots). Rows of the following requests use the exact-match
verify instead, which serves their own target distribution:

- the first decode round after a prefill (its candidates are the bonus token
  repeated, not samples of a recorded `q`);
- greedy requests (temperature 0);
- requests with top-k, top-p or min-p (block verification samples the
  temperature-only target distribution);
- batches above `TOKENSPEED_DSPARK_BLOCK_VERIFY_MAX_BS` (default 128)
  requests, where the full-vocabulary work costs more than it gains.

A batch in which every request is greedy runs no block verification at all.
`triton_full` selects the argmax route for such a batch (every row's argmax,
the same token as the top-k = 1 Gumbel draw) and replays the graph variant
`triton_full_argmax`, which holds neither the Gumbel draw nor the block
verification. Every other batch replays the `default` variant, whose generic
route serves any mix of requests and runs block verification for the rows
that can use it. A batch whose requests all sample without top-k, top-p or
min-p replays `triton_full_no_filter` instead: the no-filter Gumbel route
(0.16 ms against 0.60 ms for the generic route at 16 requests). That variant
is captured at the native verify width only, for batch sizes with no packed
(adaptive) widths; from the adaptive batch size on, the same batch replays
`default`, which has a graph at every width
(`SamplingBackend.cuda_graph_native_width_variants`). With block verification
bound the argmax and `default` variants share the adaptive verify widths
(half each), so the choice is made on the host per batch from the requests'
sampling parameters, in eager and in graph execution alike.

## Adaptive DSpark

`--enable-dsv41-adaptive-dspark` verifies only some rows of each request's
window (packed rows). On `triton_full` with the coupled draft the packed rows
are laid out in the native window (`runtime/sampling/packed_verify.py`, the
expansion the `flashinfer` sampler uses), verified, and each request's chain
is cut at the rows it computed. Both rules stay lossless under the cut:

- the exact-match rule decides position `j` from row `j` alone, so the cut
  chain is the chain of a shorter window;
- block verification of a request that computed `k + 1` rows is block
  verification of its first `k` drafts (`lengths` in `block_verify_chain`):
  the joint test is exact for any block length, and rows that were never
  computed take no part in it.

`TOKENSPEED_DSPARK_BLOCK_VERIFY_TP=1` (the per-shard verification) does not
verify packed windows and refuses them. Grammar masks, output logprobs and
synthetic acceptance are refused with packed rows, as on `flashinfer`.

## H200 launcher

`scripts/deepseek-v4.1-flash-1017-h200.sh` selects the mode with
`DSPARK_DRAFT_SAMPLING=greedy|coupled|block`. The default is `block` with
adaptive DSpark: on an 8x H200 host (TP=4) it served greedy RAG traffic as
fast as `greedy` (the argmax route) and sampled agent traffic faster (more
accepted tokens per round). `coupled` needs `ADAPTIVE_DSPARK=0`; without
DSpark set `DSPARK_DRAFT_SAMPLING=greedy`. The drafter is not reloaded by
`ts reload-forward`, so a change needs a restart.
