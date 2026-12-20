"""End-to-end timing on fixed 5/30s examples, including cached-feature loading and adapter."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'retrieval-optimization-interference-audit'))
from common import setup,restore,torch
from data import *
from infer import make_input,batch,GUIDE
from prefix import render,forced_batch
from score import parse,combine
def main():
    rows=read(OUT/'manifest.jsonl');chosen=[next(e for e in rows if e['duration_s']==d) for d in (5,30)]
    m,a,b,c=setup();restore(a,'O2');a.requires_grad_(False);res=[]
    with torch.inference_mode():
        for e in chosen:
            dur=e['duration_s'];r=e['rows']['joint_list'];lim=512 if dur<20 else 1200
            for cond in ('original','guidance','standalone_combined','self_prefix'):
                torch.cuda.synchronize();start=time.perf_counter();tokens=0;ins=0
                def gen(row,q=None,prefix=None):
                    nonlocal tokens,ins
                    inp=make_input(m,b,c,row,q);p=forced_batch(b,[inp],[prefix],lim)[0] if prefix else batch(b,[inp],lim)[0]
                    tokens+=p['generated_tokens'];ins+=p['input_tokens'];return p
                if cond in ('standalone_combined','self_prefix'):
                    bp=gen(e['rows']['beat_list']);dp=gen(e['rows']['downbeat_list'])
                    if cond=='self_prefix':
                        be,_=parse(bp['text'],dur,'beat_list');de,_=parse(dp['text'],dur,'downbeat_list')
                        ev=combine([t for t,k in be],[t for t,k in de])
                        ids=b.tokenizer.encode(render([(t,k) for t,k in ev if t<2]),add_special_tokens=False)
                        gen(r,prefix=ids)
                else:gen(r,r['question']+(GUIDE if cond=='guidance' else ''))
                torch.cuda.synchronize()
                res.append({'id':e['id'],'condition':cond,'wall_s':time.perf_counter()-start,
                            'input_tokens_sum':ins,'output_tokens_sum':tokens})
    (OUT/'latency_e2e.json').write_text(json.dumps({'scope':'Single-item wall time including cache load, adapter and generation; model already loaded. Two fixed examples, no warmup correction.','rows':res},indent=2)+'\n')
if __name__=='__main__':main()
