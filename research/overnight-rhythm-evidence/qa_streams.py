"""Bounded stream-neutralization QA on the fixed causal recipient panel."""
import sys,json,os,dataclasses
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from probes import freeze,sha
from timing import OUT,dump
from qa_score import parse_answer,truth,evalone
from timing import paired,lines,statistics,collections
from beatllm.encoders.base import FeatureStream
def run():
    man={r['id']:r for r in freeze()['dev']}
    plan=json.loads((OUT/'qa_plan.json').read_text())
    path=OUT/'qa_streams_raw.jsonl';old=read(path) if path.exists() else []
    assert all(r['plan_sha256']==sha(OUT/'qa_plan.json') for r in old)
    done={(r['id'],r['stream'],r['task']) for r in old};assert len(done)==len(old)
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    with torch.inference_mode(),path.open('a') as out:
      for p in plan['recipients']:
       r=man[p['id']]
       for name in ('transformer','grid','subgrid'):
        if all((r['id'],name,t) in done for t in plan['prompts']):continue
        f=load_feature_cache(r['feature_cache'],device='cuda:0')
        streams={n:FeatureStream(s.values.clone(),s.times_s,s.valid,n,s.metadata) for n,s in f.streams.items()}
        streams[name].values.zero_();f=dataclasses.replace(f,streams=streams)
        fl,ft,al,at=model.adapter_inputs(f)
        m=interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)
        for task,q in plan['prompts'].items():
          if (r['id'],name,task) in done:continue
          ids=b.chat_ids([dict(role='user',content=q)],enable_thinking=False,add_generation_prompt=True)
          p=batch(b,[compose_question_embeddings(m,ids,b.embedding_layer)],128)[0]
          out.write(json.dumps(dict(id=r['id'],stream=name,task=task,plan_sha256=sha(OUT/'qa_plan.json'),**p))+'\n')
          out.flush();os.fsync(out.fileno())
        print(r['id'],name,flush=True)
def score():
    man={r['id']:r for r in freeze()['dev']}
    raw=read(OUT/'qa_streams_raw.jsonl');base={(r['id'],r['task']):r for r in read(OUT/'qa_raw.jsonl') if r['condition']=='actual'}
    rows=[]
    for r in raw:
      t=r['task'];g=truth(man[r['id']])[t];p=parse_answer(r['text'],t,r['eos'])
      b=base[r['id'],t];bp=parse_answer(b['text'],t,b['eos'])
      rows.append(dict(id=r['id'],stream=r['stream'],task=t,metrics=evalone(p,g,t),baseline=evalone(bp,g,t)))
    lines(OUT/'qa_streams_scored.jsonl',rows);out={}
    for stream in ('transformer','grid','subgrid'):
      for t in ('tempo','bars'):
        rs=[r for r in rows if r['stream']==stream and r['task']==t]
        keys=('valid','exact','within') if t=='tempo' else ('valid','exact','first','modal','ordered_fraction')
        out[stream+'|'+t]=dict(n=len(rs),metrics={k:statistics.mean(float(r['metrics'][k]) for r in rs) for k in keys},
          minus_actual={k:paired([float(r['metrics'][k])-float(r['baseline'][k]) for r in rs]) for k in keys})
    dump(OUT/'qa_streams_summary.json',out)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','score']);a=p.parse_args()
    (run if a.action=='run' else score)()
