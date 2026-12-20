"""Check batched versus single-item greedy decoding before interpreting interventions."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'retrieval-optimization-interference-audit'))
from common import setup,restore,torch
from data import *
from infer import make_input,batch
def main():
    rows=read(OUT/'manifest.jsonl')
    selected=[next(e for e in rows if e['duration_s']==d) for d in (5,10,20,30)]
    m,a,b,c=setup();restore(a,'O2');a.requires_grad_(False)
    result=[]
    with torch.inference_mode():
        for d,e in zip((5,10,20,30),selected):
            inp=make_input(m,b,c,e['rows']['joint_list'])
            single=batch(b,[inp],512 if d<20 else 1200)[0]
            result.append({'id':e['id'],'single':single['text'],'historical':e['original']['text'],
              'single_ids':single['token_ids'],'historical_equal':single['text']==e['original']['text']})
        # Different inputs in one batch, matching the original generation approach.
        for d in (5,10,20,30):
            es=[e for e in rows if e['duration_s']==d][:4]
            ins=[make_input(m,b,c,e['rows']['joint_list']) for e in es]
            ps=batch(b,ins,512 if d<20 else 1200)
            for e,p in zip(es,ps):
                result.append({'id':e['id'],'batched':p['text'],'historical_equal':p['text']==e['original']['text']})
    (OUT/'batch_parity.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
