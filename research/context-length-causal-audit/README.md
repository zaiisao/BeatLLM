# Context length causal audit

Run from the repository root on the research server. The scripts use the existing project Qwen environment and offline snapshots. Inspect GPU reservations and nvidia-smi before selecting an idle device.

~~~sh
. research/context-length-causal-audit/env.sh
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/project.py
CUDA_VISIBLE_DEVICES="" "$PY" research/context-length-causal-audit/donors.py
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/contracts.py
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/run.py primary
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/run.py position
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/run.py extended
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/run.py standalone
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/position_extra.py
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/maskcheck.py
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/history.py
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/factorial.py
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/durations.py
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/broad.py
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/cost.py
CUDA_VISIBLE_DEVICES="" "$PY" research/context-length-causal-audit/representations.py
CUDA_VISIBLE_DEVICES="" "$PY" research/context-length-causal-audit/provenance.py
CUDA_VISIBLE_DEVICES="" "$PY" research/context-length-causal-audit/analyze.py
~~~

The projection cache is outside Git under /tmp/beatllm-context-projections. Inference runners resume by stable keys and reject changed configurations. The source panel and donor assignments are already frozen in the experiment directory. Rebuilding them is unnecessary. See PROTOCOL.md and EXECUTION.md for scope and execution details.

Additional runs and final analyses (after the preceding jobs finish):

~~~sh
. research/context-length-causal-audit/env.sh
CUDA_VISIBLE_DEVICES=0 "$PY" research/context-length-causal-audit/full_history.py
CUDA_VISIBLE_DEVICES=2 "$PY" research/context-length-causal-audit/surround_fixed.py
CUDA_VISIBLE_DEVICES=2 "$PY" research/context-length-causal-audit/scope_control.py
CUDA_VISIBLE_DEVICES="" "$PY" research/context-length-causal-audit/adapter_details.py
CUDA_VISIBLE_DEVICES="" "$PY" research/context-length-causal-audit/analyze.py
CUDA_VISIBLE_DEVICES="" "$PY" research/context-length-causal-audit/supplement.py
CUDA_VISIBLE_DEVICES="" "$PY" research/context-length-causal-audit/regression.py
CUDA_VISIBLE_DEVICES="" "$PY" research/context-length-causal-audit/tables.py
CUDA_VISIBLE_DEVICES="" "$PY" research/context-length-causal-audit/verify.py
~~~

Additional analysis commands after all GPU runs and final status:

~~~sh
. research/context-length-causal-audit/env.sh
export CUDA_VISIBLE_DEVICES=""
"$PY" research/context-length-causal-audit/primary_summary.py
"$PY" research/context-length-causal-audit/duration_contrasts.py
"$PY" research/context-length-causal-audit/audio_controls.py
"$PY" research/context-length-causal-audit/geometry_link.py
"$PY" research/context-length-causal-audit/error_modes.py
"$PY" research/context-length-causal-audit/full_parity.py
"$PY" research/context-length-causal-audit/full_token_analysis.py
"$PY" research/context-length-causal-audit/status.py
"$PY" research/context-length-causal-audit/hashes.py
sha256sum -c experiments/context_length_causal_audit/SHA256SUMS
~~~

Run status and hashes after all result files and reports are final. The hash list excludes itself. The historical readout reconstruction in representations.py uses the existing historical training feature cache; no production model is updated.
