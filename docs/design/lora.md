# LoRA serving

A server loads every adapter it serves at startup (`--enable-lora
--lora-modules NAME=PATH ...`), each request picks one by name or none, and
requests on different adapters and on the base model share batches, CUDA
graphs and the prefix cache. LoRA is a parameter of the one execution path:
the same forward runs with or without adapters, and a batch without adapter
rows is bit-identical to a server without LoRA.

## Where the delta is added

`LinearBase.lora` (a `LoraLinear`, None without LoRA) is the only hook into
dense models. A column or row parallel linear adds its delta inside its own
`forward`, on this rank's output before any all-reduce, so tensor
parallelism needs no LoRA-specific communication. Models do not call LoRA
themselves; the manager resolves PEFT module names onto linears through the
model's stacked-params table and `lora_module_path`, and refuses a name it
cannot place.

Consequences that are deliberate:

* A linear whose input arrives pre-quantized takes the activation the codes
  were made from as `lora_input`; the delta is never computed from FP8 codes.
* A kernel that runs a linear's weights in place of its `forward` (a fused
  decode projection, MegaMoE's fused shared expert) skips the delta. The
  model either takes its unfused path when the linear has `lora`, or marks
  the linear `lora_bypassed_by`, which the manager refuses for a target.
  `--decode-monokernel` runs its own GEMMs and is refused with LoRA.
* Routed experts take LoRA on the Triton BF16 and block-FP8 experts only
  (`MoELayer.lora`, a `LoraExperts`): each rank holds the rows of its MoE TP
  partition and the down deltas add up in the layer's all-reduce. Expert
  parallelism is refused.
* Eager encoder towers (a vision tower of plain `nn.Linear`) take LoRA
  through `EncoderLoraHost`: the embedder runs one encoder call per adapter,
  and a multimodal item's cache key includes its request's adapter. An
  encode worker (EPD) does not know the adapter and is refused.

## Segments

Which rows use which adapter is one set of device tensors shared by every
LoRA call of a forward (`LoraSegments`), refilled before each forward from a
pinned staging ring. A slot's ring entry is reused only after the event of
its last copy completes: with overlap scheduling the host prepares the next
forward while the previous copy may still be queued.

Rows are sorted by adapter slot. Segment `s` is slot `s`, base rows are in
no segment, and the kernels' launch grid is slots by rows of the call. It
never depends on how many requests the batch holds, so a graph captured for
one request count replays for any other. Per-request segments were tried
and broke graph replay; do not return to them.

A row of a LoRA call is a row of the forward. A model that drops rows
partway through a forward (DeepSeek V4.1's CED decoder layers keep each
request's tail) mixes in `LoraRowsHost` and calls `narrow_lora_rows` where
it drops them, which rewrites the segments for the kept rows with device ops.
Any other row subset reaching a LoRA call is a bug: the kernels index rows by
the forward's layout.

## Prefix cache

A request on an adapter hashes its prompt under the adapter's namespace,
`lora:` plus a SHA-256 of the adapter files, as `RequestSpec.prefix_namespace`
(see `cache-concepts.md`). KV is reused only among requests on byte-identical
adapter weights, also across names and restarts through L3; base requests
use the empty namespace. Keying by adapter name was rejected: a name can
point at different weights.

## Ingress

A request names its adapter (`lora_path` on the HTTP APIs, `lora_name` on
the wire). ts-control maps names to ids by `--lora-modules` order, 1-based,
0 for the base model, and rejects unknown names with 400. The id travels
with the request to the data plane, which looks up its slot. Every loaded
adapter stays resident; there is no load or unload at runtime.

## Diffusion pipelines

Video, image and music pipelines fuse one adapter into the weights at load
(`--lora COMPONENT=PATH`, `--lora-scale`), before anything copies them
(AdaLN memo, context-parallel ranks, an AR engine's weights). One adapter per
server; per-request selection does not apply to these pipelines.

## Not supported

Attention data parallelism, pipeline parallelism, expert parallelism on
adapted experts, `--decode-monokernel`, an encode worker for vision LoRA, and
loading or unloading adapters while serving.
