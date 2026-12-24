# Transformer versus TCN adapter

## Status

The implementation, fold-0 data setup, and real-model preflight are complete.
Both 6,000-update runs are active. As of 2026-12-24 10:55 UTC, the Transformer
has reached step 2,317 and the TCN step 2,252. Both step-2,250 checkpoints are
saved. Five-second evaluations at steps 250 and 1,000 are complete for both
arms. The step-3,000 evaluation configs are prepared; the paired evaluation
will start once both step-3,000 checkpoints are saved. Thirty-second and
step-6,000 evaluations remain pending, so no final adoption recommendation is
made.

## Hypothesis and intervention

The experiment tests whether a residual dilated TCN is a more effective
contextualizer than the existing Transformer adapter. The TCN uses seven
width-256, kernel-3 convolutions with dilations 1, 2, 4, 8, 16, 32, and 64,
GELU, and symmetric padding. Its theoretical receptive field is 255 frames.

Each stream is placed in separate channels on the 50 Hz frame timeline at its
nearest frame. A presence channel marks actual tokens, leaving sparse gaps
unobserved. TCN outputs are sampled at the same indices and added to the
original projected stream tokens. This alignment is part of the intervention.
The Transformer remains the default contextualizer and retains its original
state-dict keys and seeded initialization.

## Protocol and data

Both configs use the frozen Explore This fold-0 checkpoint, Qwen3.5-9B revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, seed 20261207, AdamW at 2e-5,
weight decay 0.01, 50 warmup updates, cosine scheduling, gradient clipping at
1.0, one example per update, and 6,000 optimizer updates. Checkpoints are saved
every 250 updates. The only configured arm difference is the contextualizer
and output directory.

The local `author_fold0.ckpt` has SHA-256
`fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc`, matching
the encoder hash in the historical development panels.

The current prep script produced 507,812 training rows and 76,859 fold-0
validation rows from 3,985 train and 571 validation recordings. The upstream
provider excluded GTZAN. The historical 5-second and 30-second development
panels contain 279 and 295 examples from the same 59 fold-0 validation
recordings. Their schema was mapped to the current `MusicQA` row format without
changing the examples; all 574 answers matched the current annotation-derived
targets. The panels have no recording overlap with training. The 5-second panel
is used for training validation; both panels are reserved for checkpoint
evaluation.

Both training processes use the same generated fold-0 training and validation
manifests. SHA-256: training
`e56457a116dd3d2ffd29b8862ba8b0b2c5971e79cf3bffdec65589a862199b56`, validation
`b37f798435494eb53088634c385d0884c9660ad763a6e73a308f3863fb0aa0c5`. The
development panel hashes are 5-second
`f9fb28b07175874f1584136bde43bfda026d44f8c9e5b172b2d0f5f7619c8f0d` and
30-second `eb5da8ec3bbe63a3c1953368a6208db09ff0a2219fb53ae6f68a5ca4a50462b8`.

## Checks completed

- The existing unittest suite passed: 8 tests, including the new TCN stream
  coordinate and frozen-model gradient test.
- The initial real encoder load exposed a stale hidden-dimension lookup. It now
  reads `frontend.linear.out_features`; the fold-0 model then loaded and
  returned 250 Transformer frames, 5 Grid tokens, and 8 Subgrid tokens for a
  5-second excerpt.
- Both real arms loaded the cached Qwen revision, took an AdamW update, and
  generated a response on an A6000. All adapter parameters received gradients;
  the encoder and language model remained frozen. Peak allocated memory was
  36.8 GiB on one RTX A6000.
- Trainable parameters: Transformer 3,139,066; TCN 3,135,226.
- Five smoke updates averaged 2.37 s/update for Transformer and 2.29 s/update
  for TCN. Ten validation examples took 4.4 s per arm. A short generation
  finished in 0.5 s for the sampled example; this is not representative of all
  trained outputs.
- The original Transformer adapter retains all 49 state-dict keys and seeded
  initial values.

## Checkpoint results so far

Recording-macro standalone and joint tracking F1 at 50 ms on the paired
five-second panel:

| Step | Arm | Beat | Downbeat | Joint beat | Joint downbeat |
| ---: | --- | ---: | ---: | ---: | ---: |
| 250 | Transformer | 0.205 | 0.094 | 0.205 | 0.049 |
| 250 | TCN | 0.315 | 0.090 | 0.263 | 0.023 |
| 1,000 | Transformer | 0.584 | 0.476 | 0.545 | 0.286 |
| 1,000 | TCN | 0.489 | 0.463 | 0.519 | 0.334 |

At step 250, paired recording-level TCN-minus-Transformer deltas were +0.109
for standalone beat F1 (59 recordings; approximate 95% normal CI +0.050 to
+0.169), −0.003 for standalone downbeat F1 (57; −0.043 to +0.037), +0.058 for
joint beat F1 (59; +0.005 to +0.111), and −0.025 for joint downbeat F1 (57;
−0.064 to +0.014). At step 1,000 the corresponding deltas were −0.094 (59;
−0.166 to −0.023), −0.013 (57; −0.092 to +0.065), −0.026 (59; −0.097 to
+0.045), and +0.048 (57; −0.054 to +0.150). The reversal between checkpoints
means these intermediate results do not establish an architecture winner.
Complete raw predictions and summaries are saved in `results/`.

The runs use the installed `beatlab-beat-transformer` environment with CUDA
PyTorch 2.7.1 and Transformers 5.17.0. An existing Accelerate 1.7.0 package is
exposed through a temporary `/tmp` overlay because the environment itself lacks
it; no shared environment or repository dependency was modified. With device
access, CUDA reports four RTX A6000s.

## Remaining work

The active jobs are running concurrently on separate RTX A6000s. Their observed
wall throughput, including startup and periodic validation, is about 0.36
updates/s for Transformer and 0.35 updates/s for TCN. Log snapshots through
steps 2,317 and 2,252 are saved in `results/training-logs/`. The step-1,000
optimized evaluation took about 5 minutes for Transformer and 7 minutes for
TCN on the full five-second panel. The historical O2-250 adapter checkpoint
was not found in the searched experiment artifact directories, so its optional
reproduction check remains unverified. Full training, step-3,000 and step-6,000
results, the thirty-second comparison, final efficiency measurements, and the
adoption recommendation are still pending.
