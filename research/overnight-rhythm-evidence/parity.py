"""Replay the historical fresh batch groups without joining labels."""
import sys, json, os
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from common import O2, EXPECTED
from data import OUT as OLD
OUT=Path('experiments/overnight_rhythm_evidence')
def main():
    rows=read(OLD/'manifest.jsonl')
    old={(x['id'],x['task']):x for x in read(OLD/'original_0.jsonl')}
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    results=[]
    with torch.inference_mode():
        for duration,n in [(5,8),(30,4)]:
            group=[r for r in rows if r['duration_s']==duration][:n]
            inputs=[make_input(model,b,cfg,r['rows']['joint_list']) for r in group]
            preds=batch(b,inputs,512 if duration==5 else 1200)
            for r,p in zip(group,preds):
                prev=old[r['id'],'joint_list']
                results.append(dict(id=r['id'],tokens_equal=p['token_ids']==prev['token_ids'],
                    text_equal=p['raw_text']==prev['raw_text'],eos_equal=p['eos']==prev['eos'],
                    fresh=p,previous_text=prev['raw_text']))
    tmp=OUT/'parity.tmp';tmp.write_text(json.dumps(results,indent=2)+'\n');tmp.replace(OUT/'parity.json')
    print('parity',len(results),'tokens',sum(r['tokens_equal'] for r in results),'text',sum(r['text_equal'] for r in results),flush=True)
if __name__=='__main__':main()
