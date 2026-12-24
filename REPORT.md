# Transformer versus TCN adapter

## Status

The adapter implementation and experiment configurations are prepared, but the
training and evaluation runs have not started. There are no checkpoint
trajectories, matched scores, or efficiency measurements, so this report makes
no recommendation about adopting the TCN.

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
state-dict keys and initialization.

## Intended protocol

The two configurations share the Explore This encoder selection, Qwen revision,
seed, data paths, inference settings, optimizer settings, and 6,000-update
schedule. Checkpoints are saved every 250 updates. The supplied environment
variables must point to the official fold-0 training and validation manifests
before training. The existing evaluator can score the 5-second and 30-second
development panels once compatible manifests are available.

## Checks completed

- Python compilation and YAML parsing passed; the two configurations differ
  only in contextualizer and output directory.
- On synthetic streams, both adapters preserved token counts, timestamps, and
  stream ordering, and gradients reached all adapter parameters.
- A tiny synthetic `BeatLLM` smoke passed for both arms: one response-only loss
  and backward pass, plus fake generation. The encoder and language model had
  no gradients and remained in evaluation mode.
- The Transformer adapter had the same 49 state-dict keys and seeded initial
  values as the paper-branch implementation.
- Separate adapter calls did not share convolution state.
- `git diff --check` passed.

The existing unittest suite could not import: `mir_eval` is missing for
`tests/test_core.py`, and `beat_this` is missing for `tests/test_upstream.py`.
The synthetic smoke used a fake encoder and language model; actual Qwen
training and generation were not tested.

## Runtime limitations

`nvidia-smi` sees four RTX A6000s when run with device access, but the available
PyTorch 2.2.0 environment reports CUDA unavailable and zero visible devices.
The active system Python lacks PyTorch and Transformers. No available
environment has the required Transformers, Beat This, and Explore This packages.
The Explore This checkpoint and data root were not found or configured. The
cached Qwen model alone is insufficient to run the project.

Existing historical development manifests are not compatible with the current
`MusicQA` interface: they lack the current `frames` rows and refer to old
spectrogram and feature-cache locations. No training or generation steps,
checkpoint evaluation, O2-250 reproduction, or model comparison were run.
