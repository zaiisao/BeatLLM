# Joint tracking mode recovery

This is a frozen-model, development-only audit. The authorized panel contains the same 59 recordings at 5, 10, 20 and 30 seconds. O2-250 and the official Explore This checkpoint are checksum-verified. The cached Qwen3.5-9B revision is c202236235762e1c871ad0ccb60c8ee5ba337b9a. No training occurs.

## Reproduction

Run from the repository root with the Qwen Python environment, CUDA available, and the historical server artifacts present at the paths recorded in data.py and the preceding audit's common.py. The local-audio phase also needs einops and rotary-embedding-torch. The run used locally installed einops 0.8.1 and rotary-embedding-torch 0.9.1 on the Python path.

```sh
export PY=/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python
export PYTHONPATH="$PWD:$PYTHONPATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=research/joint-tracking-mode-recovery
$PY "$D/data.py"
CUDA_VISIBLE_DEVICES=0 $PY "$D/infer.py" --phase standalone
CUDA_VISIBLE_DEVICES=2 $PY "$D/infer.py" --phase guidance
CUDA_VISIBLE_DEVICES=2 $PY "$D/infer.py" --phase original
CUDA_VISIBLE_DEVICES=0 $PY "$D/prefix.py" --shard 0
CUDA_VISIBLE_DEVICES=2 $PY "$D/prefix.py" --shard 1
cat experiments/joint_tracking_mode_recovery/prefix_part0.jsonl \
    experiments/joint_tracking_mode_recovery/prefix_part1.jsonl > experiments/joint_tracking_mode_recovery/prefix.jsonl
CUDA_VISIBLE_DEVICES=2 $PY "$D/prefix.py" --control
$PY "$D/segment_gate.py"
```

If segment_gate.json indicates proceed, run both modes with separate available GPUs. The local mode re-encodes each spectrogram crop with frozen Explore This. Five-second windows overlap by one second and ownership is split at overlap midpoints. The final window can be shorter.

```sh
CUDA_VISIBLE_DEVICES=2 $PY "$D/segments.py" --mode full
CUDA_VISIBLE_DEVICES=0 $PY "$D/segments.py" --mode local
CUDA_VISIBLE_DEVICES=2 $PY "$D/latency.py"
CUDA_VISIBLE_DEVICES=0 $PY "$D/segment_latency.py"
$PY "$D/summarize.py"
$PY "$D/diagnostics.py"
$PY "$D/contrasts.py"
$PY "$D/replay_audit.py"
$PY "$D/tempo_controls.py"
$PY "$D/verify.py"
$PY "$D/report.py"
```

Inference scripts resume from existing JSONL rows. Preserve the original four-row batch groups for token replay parity. Prefixes are forced through the normal cached generation path, and the entire suffix token sequence is checked against a freshly captured original. The earlier prefill implementation and its partial outputs are retained solely for compatibility provenance. They are excluded from the main results.

Historical canonical parsing follows the previous joint scorer. Strict grammar validity and strict-only F scores are reported separately. The permissive parser provides an additional sensitivity analysis. Continuous reference times are recovered from hash-verified development annotations. Frame scores use 50 Hz quantization. All confidence intervals resample recordings in pairs with 20,000 draws.

The report incorporates the interpretation in experiments/joint_tracking_mode_recovery/decision.md. The archived escaped-newline guidance run is excluded from the primary comparison.
