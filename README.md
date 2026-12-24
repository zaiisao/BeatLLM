# BeatLLM

A small trainable adapter connects a frozen beat-tracking encoder to a frozen
language model. Timestamp tokens identify local musical frames at 50 Hz.
Explore This can expose its Transformer, Grid and Subgrid streams; Beat This!
exposes its selected Transformer hidden states.

For long tracking queries, the encoder sees the entire excerpt. The adapter
and LLM process overlapping five-second windows, and the generated events are
stitched using midpoint ownership. The model receives continuous features,
never reference events or the native tracker's decoded list.

## Install

```sh
git clone --branch paper/beatllm-minimal --recurse-submodules https://github.com/zaiisao/BeatLLM.git
cd BeatLLM
# Use an appropriate PyTorch/torchaudio CUDA environment for your hardware.
python -m pip install -e external/beat-this -e external/explore-this
python -m pip install -e .
```

Upstream model, preprocessing, dataset, augmentation and checkpoint code lives
in the pinned submodules. We do not copy or maintain those implementations.

## Data

Both encoder choices use the Beat This upstream dataset API and its native data
layout, with preprocessed spectrograms in `audio/spectrograms/` and annotation
datasets in `annotations/`.
Run the upstream preprocessing scripts for new audio. Use the upstream split
files and a checked recording-level partition. The annotation submodule can
serve as the `annotations` directory.

BeatLLM uses explicit JSONL manifests. The default manifest command reads the
upstream training and validation partitions. GTZAN remains excluded from both
development partitions by the upstream split module. Externally prepared
manifests must respect the same held-out benchmark partition.

```sh
export BEAT_DATA_ROOT=/path/to/data
python -m scripts.prepare_data --data-root "$BEAT_DATA_ROOT" --split train --output train.jsonl
python -m scripts.prepare_data --data-root "$BEAT_DATA_ROOT" --split val --output dev.jsonl
# For official cross-validation fold 0, add --fold 0 to both commands.
# python -m scripts.prepare_data --data-root "$BEAT_DATA_ROOT" --split val --fold 0 --output dev_fold0.jsonl
export TRAIN_MANIFEST="$PWD/train.jsonl"
export DEV_MANIFEST="$PWD/dev.jsonl"
```

Existing manifests remain usable directly for historical reproduction.

One manifest row looks like this (illustrative IDs):

```json
{"recording_id":"corpus/recording","start_frame":0,"frames":250,"task":"joint_list"}
```

Optional `question` preserves the exact prompt. Optional `answer` is checked
against annotations for the five built-in tasks. Additional validated QA tasks
can supply both explicitly. The native availability mask distinguishes missing
downbeat annotation from an annotated empty list. The default manifest builder
uses fixed nonoverlapping crops including the final partial crop. This is a
simple new data-exposure protocol, not the historical O2 training schedule.
Existing exact panels can be represented by their original start frames, frame
counts, task and question. Use a reviewed manifest conversion for old formats.

## Train

```sh
export EXPLORE_THIS_CHECKPOINT=/path/to/author_fold0.ckpt
python -m scripts.train configs/explore-qwen.yaml
# Or use a verified Beat This! checkpoint:
export BEAT_THIS_CHECKPOINT=/path/to/beat_this.ckpt
python -m scripts.train configs/beat-this-qwen.yaml
```

PyTorch AdamW trains only the adapter; both upstream models remain frozen and
in evaluation mode. The learning-rate schedule, seed, update count, gradient
accumulation and checkpoint interval are explicit YAML settings. Validation
reports response-token cross-entropy. Select final checkpoints on an authorized
development panel using the evaluation script and prespecified criteria.
The example schedules are starting points, not claims to reproduce O2 training.

Change `llm.name`, revision, loader and template options for other LLMs.
Qwen3.5 uses the multimodal loader with thinking disabled. Ordinary causal
language models use the causal loader. The adapter projection is sized from
the model's input embeddings. Alternative backbones need separately trained
adapters and model-specific smoke tests.

## Track or answer questions

Set `adapter_checkpoint` in your configuration to a trusted adapter file.
For example, the historical O2-250 adapter uses the `adapter` state dictionary.
No conversion layer or alternate architecture is needed. Use the verified
checkpoint hashes in PROVENANCE.md.

```sh
python -m scripts.evaluate configs/explore-qwen.yaml dev.jsonl runs/predictions.jsonl
```

This writes the raw generated windows, stitched events, references and
per-example scores, with strict validity kept separate. Event F1 is computed
against continuous reference seconds at 20, 50 and 70 ms using mir_eval's
one-to-one matching. Examples without reference events are excluded from the
corresponding tracking metric and strict F1; their counts are saved in the
summary JSON next to the prediction file. Summary metrics average examples per
recording first, then recordings.
Tempo uses absolute BPM error and ±0.51 BPM accuracy; bar counts use ordered
exact, first and modal accuracy. MAE is conditional on valid matched values.
Whole-excerpt QA uses a single prompt; local event stitching is used only for
tracking questions. For full-context tracking, set `inference.length` at least
as long as the excerpt and use a sufficient generation budget.

## Implementation

| File | Responsibility |
| --- | --- |
| beatllm/encoders.py | Load the frozen upstream trackers, extract feature streams |
| beatllm/explore_features.py | Explore This V2 feature mathematics |
| beatllm/adapter.py | Small trainable multistream Transformer |
| beatllm/model.py | Hugging Face loading, timestamp interleaving, answer-only loss and generation |
| beatllm/data.py, tasks.py | Upstream dataset wrapper and QA targets |
| scripts/prepare_data.py | Manifest generation |
| scripts/inference.py | Local window ownership and event parsing |
| scripts/metrics.py, scripts/evaluate.py | Standard event evaluation |
| scripts/train.py | Adapter training |
| beatllm/config.py | Load experiment YAML files |

## Verification and historical research

```sh
python -m unittest discover -s tests -v
```

The experimental history remains in the existing Git branches, including the
complete [overnight study](https://github.com/zaiisao/BeatLLM/tree/research/overnight-rhythm-evidence-20261223-053250)
and [causal audit](https://github.com/zaiisao/BeatLLM/tree/research/context-length-causal-audit).
This branch is a fresh reference implementation for review. It does not
replace the historical pipeline or change the running experiment branches.
See PROVENANCE.md for the verification status and remaining server checks.
