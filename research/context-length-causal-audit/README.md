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
