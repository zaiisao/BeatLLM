"""Maximize each fixed dense signal inside the same +/-50 ms radius.

No annotation enters candidate selection. Grid activation is a tatum proxy;
subgrid off-support scores are explicitly diagnostic.
"""
import sys,json,os,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from timing import *
from provenance import sha
import numpy as np
def skeletons():
    full={r['id']:r for r in read(OLD/'original_0.jsonl')}
    st={(r['id'],r['task']):r for r in read(OLD/'standalone_0.jsonl')}
    for r in read(OLD/'historical_standalone.jsonl'):st[r['id'],r['task']]=r['prediction']
    out={}
    for r in read(OLD/'manifest.jsonl'):
        if r['duration_s']!=30:continue
        i=r['id'];p=full[i];joint=parse(p['text'],30,'joint_list',p['eos'])[0]
        b=[]
        for task in ('beat_list','downbeat_list'):
            p=st[i,task];b.append([t for t,k in parse(p['text'],30,task,p['eos'])[0]])
        out[i]=dict(native=native_events(r['native']),joint=joint,combined=combine(*b))
    return out
def select(s,t,values,valid=None):
    ds=[]
    for x,k in s:
        ix=np.flatnonzero((abs(t-x)<=.05+EPS)&(valid if valid is not None else True))
        if not len(ix):ds.append(0.);continue
        j=min(ix,key=lambda j:(-values[k][j],abs(t[j]-x),t[j]))
        ds.append(float(t[j]-x))
    return safe_shift(s,ds,30)
def run_et():
    import torch
    from segments import crop,CKPT,UP
    from beatllm.encoders.explore_this import ExploreThisEncoder
    assert sha(CKPT)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
    enc=ExploreThisEncoder(CKPT,'cuda:0','v2',UP)
    out=OUT/'dense_et.jsonl';old=read(out) if out.exists() else [];done={r['id'] for r in old}
    assert len(done)==len(old)
    sk=skeletons()
    with torch.inference_mode(),out.open('a') as f:
      for r in read(OLD/'manifest.jsonl'):
        if r['duration_s']!=30 or r['id'] in done:continue
        z=r['rows']['joint_list'];spec=crop(z,int(z['start_frame']),1500)
        o=enc.model(torch.from_numpy(spec).unsqueeze(0).to('cuda:0'))
        sub=enc.model.subgrid_processor;prob=o.subgrid_features.softmax(-1)
        pb=(prob*sub.is_beat).sum(-1)[0].cpu().numpy();pd=(prob*sub.is_downbeat).sum(-1)[0].cpu().numpy()
        grid=o.grid_activations[0].cpu().numpy();mask=o.grid_mask[0].cpu().numpy().astype(bool)
        t=np.arange(len(grid))/50
        signals={'grid_dense':({'B':grid,'DB':grid},None),
          'subgrid_offsupport':({'B':pb,'DB':pd},None),'subgrid_supported':({'B':pb,'DB':pd},mask)}
        vals={s:{name:select(ev,t,v,m) for name,(v,m) in signals.items()} for s,ev in sk[r['id']].items()}
        f.write(json.dumps(dict(id=r['id'],config='v1-dense-50ms-et',events=vals))+'\n');f.flush();os.fsync(f.fileno())
        print(r['id'],flush=True)
def run_cnn():
    import torch
    from scripts.eval_sis_arm import load_feature_cache
    from windows import sliced
    from beatllm.conventional import C001TemporalDecoder
    from c001 import CK,EXPECTED
    assert sha(CK)==EXPECTED
    torch.set_num_threads(2);model=C001TemporalDecoder().eval().requires_grad_(False)
    ck=torch.load(CK,map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);del ck
    out=OUT/'dense_c001.jsonl';old=read(out) if out.exists() else [];done={r['id'] for r in old}
    assert len(done)==len(old);sk=skeletons()
    with torch.inference_mode(),out.open('a') as f:
      for r in read(OLD/'manifest.jsonl'):
        if r['duration_s']!=30 or r['id'] in done:continue
        ft=load_feature_cache(r['rows']['joint_list']['feature_cache'])
        logits=np.empty(1500,dtype=float)
        for a,b,lo,hi in windows(30):
            start=min(a,25);v=sliced(ft,start,start+5)
            ss=[v.streams[n] for n in ('transformer','grid','subgrid')]
            z=model(*[s.values for s in ss],*[s.times_s for s in ss])[0].numpy()
            for j,x in enumerate(z):
                t=start+j/50
                if lo<=t<hi:logits[round(t*50)]=x
        t=np.arange(1500)/50
        vals={s:select(ev,t,{'B':logits,'DB':logits}) for s,ev in sk[r['id']].items()}
        f.write(json.dumps(dict(id=r['id'],config='v1-c001-logits-50ms',events=vals))+'\n');f.flush();os.fsync(f.fileno())
        print(r['id'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['et','cnn'],required=True)
    (run_et if p.parse_args().mode=='et' else run_cnn)()
