# BeatLLM

BeatLLM aligns frozen musical features with a frozen language model using a
small trainable adapter. This repository contains the publication-oriented
implementation and result documentation. Historical experiments, large
weights, private manifests, predictions, and caches are separate artifacts;
none are included in Git.

## Method and selected model

Frozen Explore This produces Transformer, Grid, and Subgrid representations.
A trainable V2 multistream adapter maps them to the hidden size of frozen
Qwen3.5-9B. The adapter interleaves frame-aligned musical states with explicit
crop-relative timestamp anchors on a 50 Hz grid using the corrected
`v2_crop_relative` coordinates. Frozen Qwen generates event lists or rhythmic
answers. Training uses ordinary autoregressive cross-entropy. Annotation
targets are supervision only and are never supplied as model inputs.

The final development-selected candidate for independent evaluation is
**O2-250**, using the full Transformer, Grid, and Subgrid interface. Its
adapter checkpoint SHA-256 is
`36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`.
O2-250 starts from S1 step 6,000 (SHA-256
`56eede4d576e82fd23928a604c3eb9f1553d0b0742e7d21b79cac9d65d8b78b2`) and
continues for 250 updates with a fresh optimizer. The checkpoints are not
distributed in this repository. O2 has comparable five-second event scores
to S1 and better event retention on the evaluated 20- and 30-second
development crops. Its exact ordered beats-per-bar and direct tempo scores
are weaker than S1. No independent evaluation has been run. See
[O2-250 model provenance](docs/FINAL_MODEL_PROVENANCE.md), the [result
ledger](docs/RESULT_LEDGER_20261205.md), the [frozen evaluation
protocol](docs/FINAL_EVALUATION_PROTOCOL_20261205.md), and the [publication
handover](docs/PUBLICATION_HANDOVER_20261206.md) for details and limits.

## Installation

Use Python 3.10 or later and install the package with the optional inference
dependencies:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[qwen,explore-this]'
git submodule update --init --recursive
```

For GPU use, install a PyTorch build compatible with the host CUDA driver
before installing this package. Set `QWEN_SNAPSHOT` to a local copy of the
pinned Qwen snapshot and set paths in a local config; do not commit weights,
credentials, private manifests, or machine-specific paths. The validated inference environment used Python 3.11, PyTorch
2.5.1+cu121, Transformers 5.12.1, Accelerate 1.14.0, Tokenizers 0.22.2,
Safetensors 0.8.0, NumPy 2.4.4, and PyYAML 6.0.3. The Qwen optional
dependencies in `pyproject.toml` are pinned to these validated versions.

The upstream source dependencies are pinned as Git submodules:

* [Explore This](https://github.com/CPJKU/explore_this), source commit
  `066c36ea8c82661b77938ee88e3e0a10070ce494`.
* [Beat This annotations](https://github.com/CPJKU/beat_this_annotations),
  source commit `fd9fcc0896cb78730bae735102c8753ef3a3badd`.

Their code and annotation licenses remain governed by the upstream license
files at those commits. The official Explore This code and weights are MIT
licensed. The public Beat This spectrogram archive is CC BY 4.0; cite and
attribute it. Original audio datasets have heterogeneous terms; this project
uses the published spectrograms and annotations and does not redistribute
source audio. Qwen use is subject to its model card and license. This
repository does not redistribute upstream weights or datasets.

## Data and artifact preparation

Use licensed audio/annotations and recording-disjoint train/development
manifests. The manifest schema is documented in
`configs/data/example_manifest_schema.json`. For training, rows must identify
the training split and reference precomputed feature caches. GTZAN is rejected
by the data preparation path; confirmation and independent evaluation data
must remain sealed until eligibility and the evaluation protocol are frozen.

```bash
python scripts/prepare_data.py \
  --input /path/to/source_manifest.jsonl \
  --output /path/to/beatllm_manifest.jsonl \
  --split train --split development
```

### Official Explore This features

Use the author-released Explore This cross-validation fold-0 checkpoint from
the share linked by the pinned [upstream README](https://github.com/CPJKU/explore_this/tree/066c36ea8c82661b77938ee88e3e0a10070ce494).
Download the fold-0 checkpoint from the official
[JKU Nextcloud share](https://cloud.cp.jku.at/index.php/s/wAkMA2T6NjxJjTo)
and set its local path. The expected SHA-256 is
`fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc`.
The extraction config `configs/official_explore_this_fold0.yaml` verifies this
identity before it reads any manifest rows. The selected S1-6000 adapter was
trained from caches numerically consistent with these official weights.

The feature extractor reads existing `[frames, 128]` log-mel arrays from the
licensed Beat This spectrogram archives; it does not load waveforms, remake
spectrograms, or regenerate annotations. Initialize the pinned code and place
the checkpoint locally:

```bash
git submodule update --init --recursive
export EXPLORE_THIS_CHECKPOINT=/path/to/official/fold0.ckpt
export BEATLLM_FEATURE_CACHE=/path/to/new_feature_cache
sha256sum "$EXPLORE_THIS_CHECKPOINT"
```

Prepare a JSONL row for each crop. It must identify the published spectrogram
archive and member, recording ID, crop start in 50 Hz frames, duration, and
`split: inference`; do not add annotation targets. Example:

```json
{"recording_id":"corpus/track-id","corpus":"corpus","split":"inference","start_frame":0,"start_s":0.0,"crop_duration_s":5.0,"frame_rate_hz":50,"duration_s":5.0,"spectrogram_archive":"/data/corpus.npz","spectrogram_key":"track-id/track.npy"}
```

Run V2 feature extraction (the pinned `external/explore-this` source is
loaded by the encoder):

```bash
python scripts/extract_features.py \
  --config configs/official_explore_this_fold0.yaml \
  --manifest /path/to/new_inputs.jsonl \
  --output-manifest /path/to/new_inputs.features.jsonl
```

Set `QWEN_SNAPSHOT` to the local Qwen snapshot at revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, then generate an answer from any
saved crop feature file. The input must be a crop-local V2 feature cache with
frame coordinates matching its duration. The model accepts variable frame
counts; longer-context accuracy has not been evaluated, and the resulting
prompt must fit the pinned Qwen snapshot's context limit:

```bash
export QWEN_SNAPSHOT=/path/to/Qwen3.5-9B/snapshot
python scripts/inference.py \
  --config configs/inference_o2_250.yaml \
  --checkpoint /path/to/o2_step-000250.pt \
  --features /path/to/new_feature_cache/<feature-key>.npz \
  --question "List all beat timestamps in this excerpt in ascending order, in seconds to two decimal places. Return only the list, or NONE if there are no beats."
```

The S1 training lineage starts from the recovered D_003 checkpoint, whose
initialization was a DeSTA V2 adapter. The DeSTA V2 weights, source and exact
training history were not recovered, so random-initialization-to-S1 training
is not reproducible from this release. See [the current publication handover](docs/PUBLICATION_HANDOVER_20261206.md) for the verified continuation recipe and its reproducibility limits.

## Inference and scoring

```bash
python scripts/evaluate.py \
  --config /path/to/local_config.yaml \
  --checkpoint /path/to/adapter_checkpoint.pt \
  --manifest /path/to/development.jsonl \
  --output /path/to/predictions.jsonl
```

For saved event predictions, use original continuous annotation times and
crop-relative seconds:

```bash
python scripts/score_continuous.py \
  --input /path/to/events.jsonl \
  --output /path/to/event_scores.json
```

This evaluator uses one-to-one continuous-time matching at 20, 50, and 70 ms.
Historical integer-frame results are separate. QA reporting distinguishes
strict exact strings from task-aware recoverable correctness; these metrics
must not be combined. See the frozen protocol and canonical result ledger for
row eligibility, baselines, uncertainty estimates, and complete artifact
identities.

## Scope and limitations

All reported results in this release are development evidence. No independent
generalization result is available. C_001 is a conventional CNN baseline;
the current continuous-time common-panel comparison favors C_001 beat F1, so
the paper must report that result directly. Feature zeroing is an
inference-time sensitivity control, not a matched architectural ablation.
Grid values were zeroed while its time coordinates and token slots remained;
this does not establish that Grid is unnecessary. Held-out paraphrases are
not unseen-task transfer.

The full research snapshot remains preserved separately from this publication
repository. The source and checkpoint identities, historical results,
negative findings, development-only scope, one-crop tensor parity, and
byte-identical 829-row generation replay are documented in `docs/` and
`results/parity/`. The selected model was not retrained or modified during
release preparation.
