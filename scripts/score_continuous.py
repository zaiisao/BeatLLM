#!/usr/bin/env python3
"""Score JSONL rows with crop-relative reference_times_seconds and prediction_times_seconds."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from beatllm.evaluation.continuous import match_seconds

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 rows=[json.loads(x) for x in Path(a.input).read_text().splitlines() if x.strip()]
 groups=defaultdict(list)
 for row in rows:
  for k in ('recording_id','event','reference_times_seconds','prediction_times_seconds'):
   if k not in row: raise ValueError(f"row missing {k}")
  for tol in (.020,.050,.070):
   s=match_seconds(row['reference_times_seconds'],row['prediction_times_seconds'],tol)
   groups[(row['event'],tol)].append({'recording_id':str(row['recording_id']),'score':s})
 out={'protocol':'unquantized crop-relative seconds; inclusive one-to-one monotone matching; 20/50/70ms', 'input_rows':len(rows),'scores':{}}
 for (event,tol),items in groups.items():
  byrec=defaultdict(list);matches=preds=refs=0;errors=[]
  for item in items:
   s=item['score'];byrec[item['recording_id']].append(s.f1);matches+=s.matches;preds+=s.predicted;refs+=s.reference;errors.extend(s.errors_s)
  p=matches/preds if preds else float(not refs);r=matches/refs if refs else float(not preds)
  out['scores'].setdefault(event,{})[f'{int(tol*1000)}ms']={
   'n_recordings':len(byrec),'recording_macro_f1':float(np.mean([np.mean(v) for v in byrec.values()])),
   'pooled_precision':p,'pooled_recall':r,'pooled_f1':2*p*r/(p+r) if p+r else 0.,
   'matches':matches,'predicted':preds,'reference':refs,
   'missing':refs-matches,'additional':preds-matches,
   'matched_timing_mae_ms':float(np.mean(errors)*1000) if errors else None}
 Path(a.output).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
