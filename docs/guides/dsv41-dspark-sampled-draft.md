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
seed and position pools). Not combinable with `--enable-dsv41-adaptive-dspark`.

## Block verification: `--dsv41-dspark-block-verify`

Verifies the drafted block jointly (Sun et al., 2024, "Block verification
accelerates speculative decoding"; the rule vLLM calls
`rejection_sample_method: block`) against the draft distribution `q` the
drafter recorded for the request. It accepts at least as many tokens as the
token-wise test and keeps the target distribution. Implementation:
`python/tokenspeed/runtime/sampling/block_verify.py`.

Needs `--dsv41-dspark-coupled-draft` (the proposals must be samples of the
recorded `q`) and `--sampling-backend triton_full`, no attention DP, no PD
disaggregation. Not combinable with adaptive DSpark.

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

## H200 launcher

`scripts/deepseek-v4.1-flash-1017-h200.sh` selects the mode with
`DSPARK_DRAFT_SAMPLING=greedy|coupled|block` (`coupled` and `block` need
`ADAPTIVE_DSPARK=0`). The drafter is not reloaded by `ts reload-forward`, so a
change needs a restart.
