# Reproduction

Run from the repository root in the existing Qwen Python environment. The model
snapshot must be available locally at the path in evaluate.py or supplied with
--model. The historical matched-evidence branch provides the input JSONL files.

```bash
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python
D=experiments/constrained_event_selection_audit
$PY $D/evaluate.py
$PY $D/analyze.py
$PY $D/evaluate.py --evidence native --conditions F,A,B64,C
$PY $D/analyze.py --evidence native
$PY $D/evaluate.py --evidence o2 --conditions F,A,B64,C
$PY $D/analyze.py --evidence o2
$PY $D/evidence_audit.py
$PY $D/report.py
```

GPU 2 was an available RTX A6000. Greedy decoding uses batch size 8 and
64 tokens, or 256 for B256. Qwen weights are frozen. C and D_constrained
use token tries over all listed candidates plus NONE. ID likelihood includes
EOS and ranks length-normalized log probabilities. Token IDs, sums and means
are saved for every candidate. No event filtering is used in model prompts.
The random-ID check samples three questions per task and duration with seed
20261219, then permutes IDs independently while keeping event order fixed.

The recorded run resumed after tokenizer return-format, per-row EOS handling,
and Qwen hybrid-cache compatibility fixes. The latter uses cache reordering
with repeated indices to share prompt prefill across candidates. Outputs
already containing complete condition files are skipped; use a fresh output
directory or checkout for a clean rerun. No model training was performed.

The second stage ran because C exceeded A by at least five percentage points
and its recording-clustered paired 95% interval excluded zero. Neither ID
condition met this gate. Evidence diagnostics use targets only after inference.
