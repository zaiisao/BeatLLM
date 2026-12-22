"""Update the durable execution ledger without inspecting model scores."""
import json,os,datetime,subprocess
from pathlib import Path
OUT=Path('experiments/overnight_rhythm_evidence')
def count(name):
 p=OUT/name
 if not p.exists():return 0
 if name.endswith('.jsonl'):
  with p.open() as f:return sum(1 for _ in f)
 return 1
def main():
 p=json.loads((OUT/'protocol.json').read_text())
 jobs=[]
 for l in subprocess.check_output(['ps','-eo','pid,etime,args'],text=True).splitlines():
  if '/bin/python' in l and 'research/overnight-rhythm-evidence/' in l and ' -c ' not in l:
   parts=l.strip().split(None,2)
   if len(parts)==3:jobs.append(dict(pid=int(parts[0]),elapsed=parts[1],command=parts[2]))
 targets={'parity.json':1,'timing_summary.json':1,'native_controls.jsonl':59,'c001_peaks.jsonl':59,
  'windows_B.jsonl':472,'context_baselines.jsonl':118,'windows_C_30_all.jsonl':472,
  'latent_summary.json':1,'probe_metrics.json':1,'qa_raw.jsonl':134,'qwen_probe_done.json':1,
  'dense_et.jsonl':59,'dense_c001.jsonl':59,'standalone_full.jsonl':118,'standalone_B.jsonl':944,
  'windows_B_10_all.jsonl':177,'windows_B_20_all.jsonl':295,'context_extra.jsonl':118,
  'context_audit.json':1,'cost.json':1,'qa_atomic_raw.jsonl':72,'local_dense.jsonl':59,'local_fresh.jsonl':944,'qa_streams_raw.jsonl':72,'identity_summary.json':1}
 counts={n:dict(done=count(n),expected=v) for n,v in targets.items()}
 status=dict(start=p['start'],deadline=p['deadline'],reporting_start=p['reporting_start'],
   updated=datetime.datetime.now().astimezone().isoformat(),branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
   base=p['base'],jobs=jobs,counts=counts,
   resource_estimate='Single A6000, Qwen ~20–35 GiB; remaining context generation roughly 1–3 s/event window or 10–15 s/30s recording, variable.',
   commands=['CUDA_VISIBLE_DEVICES=0 sh research/overnight-rhythm-evidence/resume_gpu.sh',
    'sh research/overnight-rhythm-evidence/rescore.sh',
    'PYTHONPATH=. $PY research/overnight-rhythm-evidence/timing.py',
    'CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=.:/tmp/beat-mode-deps:$PWD/research/retrieval-optimization-interference-audit $PY research/overnight-rhythm-evidence/windows.py --mode B',
    'See README.md for complete resume, rescore and verification commands.'],
   artifacts=str(OUT),pending=[n for n,v in counts.items() if v['expected'] is None or v['done']<v['expected']],
   execution='Sequential GPU 0; cached input only. GPU and CPU logs are summarized in EXECUTION.md.')
 tmp=OUT/'STATUS.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(OUT/'STATUS.json')
if __name__=='__main__':main()
