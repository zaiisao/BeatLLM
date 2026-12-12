# O2-250 model provenance

## Selected candidate

O2-250 is the full three-stream adapter selected from development evidence for
the next independently authorized evaluation. Its adapter checkpoint SHA-256
is `36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`.
The checkpoint is not distributed in this repository.

The adapter has 3,139,066 trainable parameters. Frozen Explore This V2 and
Qwen3.5-9B provide Transformer (1024-D), Grid (101-D), and Subgrid (536-D)
features. Inputs use explicit 50 Hz crop-relative anchors and V2 coordinates.
The adapter uses width 256, 8 attention heads, and 2 layers.

## Training lineage

O2-250 starts from the S1-6000 adapter, whose SHA-256 is
`56eede4d576e82fd23928a604c3eb9f1553d0b0742e7d21b79cac9d65d8b78b2`, then
continues for 250 updates with a fresh AdamW optimizer. The selected recipe
uses seed 20261207, peak learning rate 2e-5, 50-update warmup, a 500-update
cosine schedule, gradient clipping at 1.0, and token-mean autoregressive
cross-entropy with target-only logits. Explore This and Qwen remain frozen.

Research provenance is source revision
`fa8469c8767b80f05738b932ae5a190d1ca612ff`; the frozen evaluation runtime was
verified against publication implementation commit
`3be24bc656eab8167b66e01ee55b102e226cff00`. The matching inference settings
are in `configs/inference_o2_250.yaml`.

## Development evidence and limits

On the 829-row five-second development panel, O2 standalone beat/downbeat
F50 are .794/.692, joint beat/downbeat are .792/.694, and joint beat MAE is
12.40 ms. O2 retained event generation better than S1 on the matched 20- and
30-second development panels. O2 exact ordered beats-per-bar accuracy is
.333 versus S1's .500; task-aware tempo accuracy is .282 versus .307. O2 also
trails native threshold/Viterbi event decoders at 20–30 seconds. Grid removal
failed predeclared practical margins, so all three streams remain enabled.

These are development results. The model was selected for independent
evaluation, but no independent, confirmation, or GTZAN evaluation has been
performed. The 30-second results do not establish full-song support. Do not
claim independent generalization or universal superiority from these results.
