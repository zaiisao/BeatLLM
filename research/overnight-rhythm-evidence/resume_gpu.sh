#!/bin/sh
set -eu
cd "$(git rev-parse --show-toplevel)"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to an available allocated GPU}"
PY=${PY:-/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH="$PWD:$PWD/research/retrieval-optimization-interference-audit:${BEAT_DEPS:-/tmp/beat-mode-deps}:${PYTHONPATH:-}"
nvidia-smi
"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
D=research/overnight-rhythm-evidence
O=experiments/overnight_rhythm_evidence
run() { echo "$(date -Is) $*"; "$PY" -u "$D/$@"; }
rows() { if [ -f "$O/$1" ]; then wc -l < "$O/$1" | tr -d ' '; else echo 0; fi; }
need() { [ "$(rows "$1")" -eq "$2" ]; }
[ -f "$O/parity.json" ] || run parity.py
need native_controls.jsonl 59 || run native.py
need dense_et.jsonl 59 || run dense_candidates.py --mode et
need context_baselines.jsonl 118 || run context_baselines.py
need windows_B.jsonl 472 || run windows.py --mode B
need windows_C_30_all.jsonl 472 || run windows.py --mode C --all-windows
run qstudy.py --mode layers
run qstudy.py --mode qa
need standalone_full.jsonl 118 || run standalone.py --mode full
need standalone_B.jsonl 944 || run standalone.py --mode B
need windows_B_10_all.jsonl 177 || run windows.py --mode B --duration 10 --all-windows
need windows_B_20_all.jsonl 295 || run windows.py --mode B --duration 20 --all-windows
need context_extra.jsonl 118 || run context_extra.py
[ -f "$O/context_audit.json" ] || run context_audit.py
"$PY" -c 'import json,sys; assert len(json.load(open(sys.argv[1]))) == 14' "$O/cost.json" 2>/dev/null || run cost.py
need qa_atomic_raw.jsonl 72 || run qa_atomic.py run
need local_dense_v2.jsonl 59 || run local_dense.py
need local_fresh.jsonl 944 || run local_fresh.py

need qa_streams_raw.jsonl 72 || run qa_streams.py run
"$PY" -c 'import json,sys; assert len(json.load(open(sys.argv[1]))) == 4' "$O/cost_controls.json" 2>/dev/null || run cost_controls.py

need range_raw.jsonl 118 || run range_control.py run
