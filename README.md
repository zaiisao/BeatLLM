# MusicLLM

MusicLLM is a local research repository for connecting frozen music-information-retrieval encoders to frozen language models through a small trainable adapter. The current reproducibility target is the Explore This → multistream adapter → explicit 50 Hz timestamp anchors → frozen Qwen path.

## Architecture

The adapter consumes crop-local Transformer, Grid and Subgrid features. It produces continuous musical tokens while native Qwen embeddings of each excerpt-relative frame timestamp are interleaved in chronological order. A frozen Qwen model generates beat, downbeat, joint, or supported short-answer responses. Only the adapter (and an optional numerical semantic projection) is trainable. Ground-truth event annotations are targets and never model inputs.

The current adapter reproduces the historical 3,139,066-parameter V2 layout. Exact implementation scope and migration limitations are in [docs/architecture.md](docs/architecture.md), [docs/migration_audit.md](docs/migration_audit.md), and [docs/migration_report.md](docs/migration_report.md).

## Clone and install

```bash
git clone --recurse-submodules <local-or-authorized-remote-url> MusicLLM
cd MusicLLM
# If submodules were not initialized during clone:
git submodule update --init --recursive
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[qwen,explore-this,test]'
```

The pinned upstream revisions are Explore This `066c36ea8c82661b77938ee88e3e0a10070ce494` and Beat This annotations `fd9fcc0896cb78730bae735102c8753ef3a3badd`. The historical model revision is recorded in `configs/model/qwen3_5_9b.yaml`; local weight hashes and checkpoint paths are tracked in `manifests/historical_artifacts.json` when available. Upstream source is not duplicated or modified.

## External artifacts and data

Audio, spectrograms, model weights, feature caches, predictions, and checkpoints remain outside Git. Configure their locations in YAML or in manifests using absolute paths, environment-variable expansion in your launch wrapper, or paths relative to a supplied root. Do not put local paths or secrets in committed configs. The official annotation submodule contains annotations from multiple datasets; construct explicit train/development manifests and never pass sealed test/confirmation records. The pipeline rejects GTZAN and non-development evaluation rows.

Manifests are JSONL. Required crop fields include `recording_id`, `corpus`, `split`, `fold`, `duration_s`, `start_frame`, `crop_duration_s`, spectrogram path/key, and crop-relative target frame arrays. See `configs/data/example_manifest_schema.json`. Feature caches use a versioned NPZ schema with per-stream values, timestamps, masks, encoder provenance, and crop context scope.

## Typical commands

Validate/filter an existing permitted manifest (outputs are never overwritten without an explicit flag):

```bash
python scripts/prepare_data.py --input /external/train_dev.jsonl \
  --output /external/musicllm-manifest.jsonl --split train --split development
```

Extract crop-local Explore This features:

```bash
python scripts/extract_features.py --manifest /external/train.jsonl \
  --checkpoint /weights/explore-this-fold0.ckpt --cache /cache/musicllm \
  --output-manifest /cache/musicllm/train.features.jsonl --feature-version v2
```

Train or resume from a configuration:

```bash
python scripts/train.py --config configs/experiments/beat_only_fold0.yaml
```

Evaluate a development manifest, preserving raw generations separately from summaries:

```bash
python scripts/evaluate.py --config configs/experiments/beat_only_fold0.yaml \
  --checkpoint /external/checkpoints/best.pt --manifest /external/dev.features.jsonl \
  --output /external/evaluation/predictions.jsonl
```

Run inference on one manifest:

```bash
python scripts/inference.py --config configs/experiments/beat_only_fold0.yaml \
  --checkpoint /external/checkpoints/best.pt --features /external/crop.npz \
  --question "List all beat timestamps."
```

The example configurations deliberately contain placeholder artifact paths and must be edited outside the source manifests before use. The scripts do not launch training automatically.

## Tests and equivalence

```bash
PYTHONPATH=. python -m pytest -q
```

CPU unit tests use synthetic features. Full model loading requires the matching Explore This checkpoint, Qwen3.5-9B weights, and compatible CUDA/Transformers dependencies. See [docs/checkpoint_compatibility.md](docs/checkpoint_compatibility.md) for what was and was not verified in this migration. A local adapter tensor equivalence check is exact; full input-to-generated-sequence equivalence remains gated on external weights and a safe inference window.

## Research history

The repository records the progression and results in [docs/experimental_history.md](docs/experimental_history.md), with a source/config/checkpoint registry in `manifests/experiment_registry.yaml`. This includes failed continuous timestamp approaches, semantic-mixture uncertainty, temporal anchoring, grounding controls, and the current cross-LLM reasoning question. It does not elevate exploratory findings into settled scientific claims.
