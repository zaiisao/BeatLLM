"""Token and event likelihood contrasts on the original full history path."""
from analyze import *
from common import QWEN
from transformers import AutoTokenizer
def main():
 tok=AutoTokenizer.from_pretrained(QWEN,local_files_only=True)
 rows=[r for r in read(D/'full_history_raw.jsonl') if r['condition']!='C0']
 idx={};out=[]
 for r in rows:
  z=token_stats(r,tok);ev=z['events']
  by={k:v['mean'] for k,v in z['kinds'].items()}
  for j in range(4):
   seq=ev[j:j+1] if j<3 else ev[3:]
   by['event_'+str(j+1) if j<3 else 'event_4plus']=avg([e['logp']/e['tokens'] for e in seq])
  by.update(first=z['first'],mean=z['mean'])
  idx[r['id'],r['cut'],r['condition']]=(r['reference_ids'],by)
  out.append(dict(id=r['id'],cut=r['cut'],condition=r['condition'],token_means=by))
 contrasts={}
 for cut in (5,15,25):
  for a,b in [('C2','C1'),('C3','C2'),('C4','C2'),('C5','C2'),('C6','C2'),('C7','C2'),('C8','C1')]:
   ids=sorted(i for i,c,k in idx if c==cut and k==a and (i,cut,b) in idx)
   assert all(idx[i,cut,a][0]==idx[i,cut,b][0] for i in ids)
   result={}
   for m in sorted({m for i in ids for m in idx[i,cut,a][1]}):
    vals=[idx[i,cut,a][1].get(m)-idx[i,cut,b][1].get(m) for i in ids
      if idx[i,cut,a][1].get(m) is not None and idx[i,cut,b][1].get(m) is not None]
    if vals:result[m]=paired(vals)
   contrasts[f'{cut}|{a}-{b}']=result
 lines(D/'full_token_rows.jsonl',out)
 dump(D/'full_token_contrasts.json',contrasts)
if __name__=='__main__':main()
