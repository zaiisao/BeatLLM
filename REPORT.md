# Transformer versus TCN adapter

## Status

The implementation, fold-0 data setup, and real-model preflight are complete.
The two 6,000-update runs and checkpoint evaluations have not started yet, so
there are no performance results or adoption recommendation.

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

The runs use the installed `beatlab-beat-transformer` environment with CUDA
PyTorch 2.7.1 and Transformers 5.17.0. An existing Accelerate 1.7.0 package is
exposed through a temporary `/tmp` overlay because the environment itself lacks
it; no shared environment or repository dependency was modified. With device
access, CUDA reports four RTX A6000s.

## Remaining work

The expected training plus repeated 5-second validation is about 4.6 hours per
arm at the measured smoke throughput; the arms can run on separate GPUs. The
checkpoint-generation evaluation time will be measured from the first saved
checkpoint. Full training, all eight checkpoint evaluations, paired metrics,
efficiency results, and the final recommendation are still pending. The
historical O2-250 adapter checkpoint was not found in the searched experiment
artifact directories, so its optional reproduction check remains unverified.
