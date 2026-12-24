# Transformer versus TCN adapter

## Status

Both fresh runs completed 6,000 updates. The matched 6,000-update 5s panels
are complete. The matched 6,000-update 30s panels are still running. This
report is interim; the adoption recommendation and final comparison require
those 30s results.

## Hypothesis and intervention

The experiment tests whether a residual dilated temporal convolution is a
better adapter contextualizer than the existing Transformer. The TCN has seven
width-256, kernel-3 convolutions with dilations 1, 2, 4, 8, 16, 32, and 64,
GELU, and symmetric padding. Its receptive field is 255 frames (about 5.1s).
Explore This's streams have different timestamps, so the TCN maps them onto a
50 Hz timeline with separate feature channels and a presence channel, then
samples the contextualized outputs back at each original token coordinate.
Original projected tokens are retained through residual connections. This
alignment is part of the architectural intervention.

The Transformer remains unchanged and keeps its original state-dict names.
The arms differ only in contextualizer and output directory. Trainable
parameters: Transformer 3,139,066; TCN 3,135,226.

## Protocol and data

Both arms used the frozen Explore This fold-0 checkpoint, frozen Qwen3.5-9B at
revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, the same manifests,
seed 20261207, AdamW (2e-5, weight decay 0.01), 50 warmup updates, cosine
schedule, gradient clipping at 1.0, one example per update, and response-only
cross-entropy. Checkpoints were saved every 250 updates. No training was
restarted.

The prepared manifests contain 507,812 training rows and 76,859 validation
rows, from 3,985 training and 571 validation recordings. Upstream BeatDataModule
excluded GTZAN. The reserved historical development panels contain 279 5s and
295 30s examples over the same 59 fold-0 recordings. All panel answers matched
the current annotation-derived targets; neither panel overlaps training.
GTZAN, independent test data, and confirmation data were untouched.

## Tracking results so far

Recording-macro standalone F1 at 50 ms:

| Updates | Panel | Arm | Beat | Downbeat |
|---:|---:|---|---:|---:|
| 250 | 5s | Transformer | 0.205 | 0.094 |
| 250 | 5s | TCN | 0.315 | 0.090 |
| 1,000 | 5s | Transformer | 0.584 | 0.476 |
| 1,000 | 5s | TCN | 0.489 | 0.463 |
| 4,750 | 5s | Transformer | 0.649 | 0.533 |
| 4,750 | 5s | TCN | 0.651 | 0.566 |
| 6,000 | 5s | Transformer | 0.658 | 0.535 |
| 6,000 | 5s | TCN | 0.628 | 0.560 |
| 4,750 | 30s | Transformer | 0.721 | 0.662 |
| 4,750 | 30s | TCN | 0.758 | 0.687 |

The 6,000-update 5s paired recording bootstrap (20,000 resamples, seed
20261224) gives TCN minus Transformer: standalone beat -3.0 points (95% CI
-9.6 to +2.9), downbeat +2.6 points (-1.4 to +6.6), joint beat -2.3 points
(-7.4 to +2.6), and joint downbeat -3.3 points (-10.7 to +3.9). The 5s
comparison alone does not meet the prespecified success threshold.

At 4,750 updates on the 30s panel, paired differences favor TCN by 3.7 points
for standalone beat (95% CI +1.5 to +6.0) and 2.6 points for standalone
downbeat (-0.1 to +5.5). Joint beat is +2.2 points (-0.0 to +4.3), and joint
downbeat +3.0 points (-0.3 to +6.2). These are intermediate checkpoint
results; the matched 6,000-update 30s comparison is pending.

Checkpoint evaluation at 3,000 updates was skipped to prioritize the final
6,000-update comparison. The user-requested 4,750 evaluations were run while
the final training updates continued.

## Efficiency findings

The two 6,000-update training runs used separate RTX A6000s. Full wall time,
including validation every 250 updates, was about 4h39m for Transformer and
4h46m for TCN: approximately 0.358 and 0.350 updates/s. Controlled update
benchmarks were 2.280s/update for the historical implementation and 2.293s
for current code, so cleanup did not explain the apparent slowdown. The
checkpoint validation passes account for much of the wall-time gap.

On the 4,750 30s panel, TCN inference took 2,298.26s and Transformer took
2,391.83s (TCN about 3.9% faster). On the final 6,000 5s panel, Transformer
took 334.62s and TCN 355.00s (TCN about 6.1% slower). The final 30s inference
timings are pending.

A separate verified code optimization reuses excerpt representations during
5s-window evaluation: a representative 5s case improved from 7.795s to
4.550s (1.71x), with 4/4 exact outputs and scores. A representative 30s case
changed from 20.102s to 19.950s (1.01x), with 3/3 exact. This is commit
`cef2b18`.

The historical runtime used Python 3.11.15, PyTorch 2.5.1+cu121, and
Transformers 5.12.1. The current training runtime used Python 3.10.20,
PyTorch 2.7.1+cu118, and Transformers 5.17.0. Both loaded Qwen weights in
BF16; current adapter/upstream features are FP32. A same-GPU prompt benchmark
was 7.486s historical vs 7.312s current with identical outputs. Version and
precision differences do not explain a current slowdown.

Both shared environments lacked `causal_conv1d` and
`flash-linear-attention`. An isolated FLA 0.5.0 test used a temporary
environment only. The causal-conv1d wheel failed to import on host GLIBC 2.31
(wheel required GLIBC 2.32). FLA changed generated text or parsed events on
some examples, so it is not a verified quality-neutral improvement and was
not installed in the shared environment.

## Checks and artifacts

The existing test suite passed (8 tests). Real-model preflight confirmed both
adapters train, generate, and preserve frozen encoder/LLM behavior. The
historical O2-250 checkpoint was not available in the searched artifact
directories, so that optional reproduction remains unverified.

Training logs and completed matched prediction files are committed under
`runs/tcn-adapter/`; large checkpoints are not committed. Commits through
the interim 6,000-update 5s results are pushed to
`research/tcn-adapter`. The final 6,000-update 30s metrics, paired
uncertainty, and recommendation will be added when those panels finish.
