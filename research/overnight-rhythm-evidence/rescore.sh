#!/bin/sh
set -eu
cd "$(git rev-parse --show-toplevel)"
PY=${PY:-/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/research/retrieval-optimization-interference-audit:${BEAT_DEPS:-/tmp/beat-mode-deps}:${PYTHONPATH:-}"
D=research/overnight-rhythm-evidence
run() { echo "$*"; "$PY" -u "$D/$@"; }
run test_timing.py
run tracking.py
run dense_score.py
run standalone_score.py
run supplement.py
run error_modes.py
run work_sensitivity.py
run qa_edit_audit.py
run probe_score.py
run latent_extra.py
run qa_score.py
run qa_streams.py score
run qa_atomic.py score
run range_control.py score
run report_tables.py
run verify.py
