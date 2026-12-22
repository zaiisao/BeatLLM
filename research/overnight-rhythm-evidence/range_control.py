"""Matched opening-range instruction on sliced and full music context."""
import sys,os,json,hashlib,collections,statistics,argparse
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from windows import music,sliced
from segments import with_music
from timing import OUT,OLD,dump,lines,paired,score,parse
SUFFIX=' Only return events from 0.00 to 5.00 seconds, using timestamps relative to the excerpt start.'
CONFIG=hashlib.sha256(('v1:C-D:opening-range:batch4:512:'+SUFFIX).encode()).hexdigest()
def run():
    rows=[r for r in read(OLD/'manifest.jsonl') if r['duration_s']==30]
    path=OUT/'range_raw.jsonl';old=read(path) if path.exists() else []
    assert all(r['config']==CONFIG for r in old)
    done={(r['id'],r['path']) for r in old};assert len(done)==len(old)
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    with torch.inference_mode(),path.open('a') as out:
      for mode in ('C','D'):
       for i in range(0,len(rows),4):
        group=rows[i:i+4]
        if all((r['id'],mode) in done for r in group):continue
        inp=[]
        for r in group:
          z=r['rows']['joint_list'];f=load_feature_cache(z['feature_cache'],device='cuda:0')
          if mode=='C':
            fl,ft,al,at=model.adapter_inputs(f);fm=(ft>=0)&(ft<5);am=(at>=0)&(at<5)
            m=interleave_explicit_anchors(fl[fm],ft[fm],al[am],at[am],b.tokenizer,b.embedding_layer,cfg)
          else:m=music(model,b,cfg,f)
          inp.append(with_music(b,m,z['question']+SUFFIX))
        for r,p in zip(group,batch(b,inp,512)):
          if (r['id'],mode) not in done:
            out.write(json.dumps(dict(id=r['id'],path=mode,config=CONFIG,**p))+'\n')
        out.flush();os.fsync(out.fileno());print(mode,i,flush=True)
def evaluate():
    man={r['id']:r for r in read(OLD/'manifest.jsonl')}
    gold={r['id']:r['events'] for r in read(OLD/'references.jsonl')}
    short={r['recording_id']:r for r in man.values() if r['duration_s']==5}
    existing={(r['id'],r['path']):r for r in read(OUT/'opening_recordings.jsonl') if r['reference']=='common'}
    rows=[]
    for p in read(OUT/'range_raw.jsonl'):
      rid=p['id'];mode=p['path'];r=man[rid];g=gold[rid];sg=gold[short[r['recording_id']]['id']]
      common=[x for x in g if x[0]<5 and any(abs(x[0]-y[0])<1e-6 and x[1]==y[1] for y in sg)]
      ev,v=parse(p['text'],5 if mode=='C' else 30,'joint_list',p['eos'])
      rows.append(dict(id=rid,path=mode,valid=v,eos=p['eos'],outside=sum(t>=5 for t,k in ev),
        metrics=score([(t,k) for t,k in ev if 0<=t<5],common)))
    lines(OUT/'range_scored.jsonl',rows);idx={(r['id'],r['path']):r for r in rows};out={}
    for mode in ('C','D'):
      rs=[r for r in rows if r['path']==mode]
      out[mode]=dict(n=len(rs),valid=statistics.mean(r['valid'] for r in rs),eos=statistics.mean(r['eos'] for r in rs),
        outside=sum(r['outside'] for r in rs),macro={k:statistics.mean(r['metrics'][k]['f'] for r in rs) for k in rs[0]['metrics']},
        minus_uninstructed={k:paired([r['metrics'][k]['f']-existing[r['id'],mode]['metrics'][k]['f'] for r in rs]) for k in rs[0]['metrics']})
    ids=sorted({r['id'] for r in rows});out['D_minus_C']={k:paired([idx[i,'D']['metrics'][k]['f']-idx[i,'C']['metrics'][k]['f'] for i in ids]) for k in rows[0]['metrics']}
    dump(OUT/'range_summary.json',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','score']);a=p.parse_args()
    (run if a.action=='run' else evaluate)()
