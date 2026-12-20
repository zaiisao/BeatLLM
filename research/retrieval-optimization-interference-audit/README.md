# Retrieval and optimization interference audit

All model weights are frozen except for temporary, restored adapter perturbations in memory. No updated checkpoint is written. The Explore This outputs are the existing crop-local feature caches. No confirmation or independent split is loaded.

Run from the repository root in the Qwen environment, with one idle GPU visible and offline model loading enabled. Historical paths and hashes are recorded in `experiments/retrieval_optimization_interference_audit/inventory.json`. Scripts use the server-side historical artifacts at those paths.

```sh
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:$PYTHONPATH"
PY=/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python
DIR=research/retrieval-optimization-interference-audit
$PY "$DIR/freeze.py"                 # refuses to replace existing frozen panel
$PY "$DIR/bundles.py"                # refuses to replace existing bundles
$PY "$DIR/full_panel.py" --freeze-only
$PY "$DIR/continuous_references.py"  # hash-verified unquantized dev annotations
$PY "$DIR/trajectories.py"           # resumable
$PY "$DIR/analyze.py"
$PY "$DIR/training_curves.py"
$PY "$DIR/gradients.py"               # temporary updates only
$PY "$DIR/functional_generation.py"   # temporary updates only
$PY "$DIR/teacher_forced.py"
$PY "$DIR/interventions.py" --phase rel
$PY "$DIR/interventions.py" --phase tracking
$PY "$DIR/representations.py"
$PY "$DIR/full_panel.py"             # selects early points by fixed rule
$PY "$DIR/summarize.py"
$PY "$DIR/tracking_errors.py"
$PY "$DIR/causal_summary.py"
$PY "$DIR/additional_summary.py"
$PY "$DIR/make_report.py"
```

Freeze commands are only needed for a fresh audit. For gradient runs split across processes use `--labels` and `--interventions` to avoid duplicate records. Historical O2 interventions used the compact structured format. B checkpoints use the full structured format and C checkpoints the compact format. Temporary SGD uses a fixed 2e-5 learning rate, with clipped and unclipped directions. AdamW uses the same rate, 0.01 weight decay and identical fresh zero-moment state for each update. All weights and random state are restored and checked after each perturbation. These are local interventions, not a continuation run.

The diagnostic panel has four recordings, one per duration and corpus, and therefore duration and corpus are confounded in this small panel. The gradient update bundles are four distinct training recordings; evaluation uses four separate development recordings. The fixed panel is exploratory. Full-panel results should be used for broader comparisons.

The original unmodified O2 full-panel control is reused only when its greedy output terminated within the historical 256-token cap. Full-panel inference uses left-padded batches after a single-item parity check, falling back to single-item decoding if the check fails. Per-checkpoint file locks permit disjoint GPU workers. Continuous scores use hash-verified original annotation seconds; frame scores use the 50 Hz quantized labels.

The model diagnostics and full-panel inference ran on NVIDIA RTX A6000 GPUs 0 and 2 using the Qwen environment. The physical device is selected with CUDA_VISIBLE_DEVICES and exposed as cuda:0 to each worker. CPU processes only scored and summarized saved outputs.
