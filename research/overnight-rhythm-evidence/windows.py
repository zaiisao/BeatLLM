"""Frozen long-encoder / local-adapter windows, plus controlled opening paths."""
import sys,json,time,hashlib,argparse,dataclasses,os
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from segments import windows,with_music
from beatllm.encoders.base import FeatureStream
from score import parse
from data import OUT as OLD
OUT=Path('experiments/overnight_rhythm_evidence')
CONFIG=hashlib.sha256(b'v1:full-ET-slice-before-adapter:5s:4s:midpoint:greedy512:O2-250').hexdigest()

def sliced(f,start,end):
    streams={}
    for name,s in f.streams.items():
        t=s.times_s if s.times_s.ndim==2 else s.times_s[None]
        valid=s.valid if s.valid is not None else torch.ones_like(t,dtype=torch.bool)
        take=valid[0] & (t[0]>=start-1e-6) & (t[0]<end-1e-6)
        streams[name]=FeatureStream(s.values[:,take],(t[:,take]-start).clamp_min(0),
                                   torch.ones((1,int(take.sum())),device=t.device,dtype=torch.bool),name,s.metadata)
    result=dataclasses.replace(f,streams=streams,duration_s=end-start,excerpt_start_s=f.excerpt_start_s+start)
    result.validate()
    return result

def music(model,b,cfg,f):
    fl,ft,al,at=model.adapter_inputs(f)
    return interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['B','C'],default='B');p.add_argument('--all-windows',action='store_true');p.add_argument('--duration',type=int,choices=[10,20,30],default=30);args=p.parse_args()
    rows=[r for r in read(OLD/'manifest.jsonl') if r['duration_s']==args.duration]
    suffix='' if args.duration==30 and args.mode=='B' else f'_{args.duration}_all' if args.all_windows else f'_{args.duration}_opening'
    path=OUT/f'windows_{args.mode}{suffix}.jsonl'
    existing=read(path) if path.exists() else []
    assert all(x['config']==(CONFIG if args.mode=='B' else CONFIG+'-C') for x in existing)
    done={(x['id'],x['window']) for x in existing}
    assert len(done)==len(existing)
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    with torch.inference_mode(),path.open('a') as out:
        for r in rows:
            ws=windows(r['duration_s'])
            pending=[(i,*w) for i,w in enumerate(ws) if (r['id'],i) not in done and (args.mode=='B' or args.all_windows or i==0)]
            if not pending:continue
            t=time.perf_counter()
            row=r['rows']['joint_list']
            f=load_feature_cache(row['feature_cache'],device='cuda:0')
            if args.mode=='C':
                fl,ft,al,at=model.adapter_inputs(f)
                full=(fl,ft,al,at)
            # Whole-interval slicing must be an identity for valid values.
            if not existing and r is rows[0]:
                whole=sliced(f,0,r['duration_s'])
                for name,s in f.streams.items():
                    mask=s.valid[0] if s.valid is not None else torch.ones(s.values.shape[1],device=s.values.device,dtype=torch.bool)
                    assert torch.equal(whole.streams[name].values,s.values[:,mask])
                del whole
            inputs=[]
            for i,start,end,lo,hi in pending:
                if args.mode=='B':
                    sf=sliced(f,start,end)
                    m=music(model,b,cfg,sf)
                else:
                    fl,ft,al,at=full
                    fm=(ft>=start)&(ft<end);am=(at>=start)&(at<end)
                    assert int(fm.sum())==round((end-start)*50)
                    m=interleave_explicit_anchors(fl[fm],ft[fm]-start,al[am],at[am]-start,b.tokenizer,b.embedding_layer,cfg)
                inputs.append(with_music(b,m,row['question']))
            torch.cuda.synchronize();prep=time.perf_counter()-t
            for j in range(0,len(inputs),4):
                preds=batch(b,inputs[j:j+4],512)
                for (i,start,end,lo,hi),pred in zip(pending[j:j+4],preds):
                    ev,_=parse(pred['text'],end-start,'joint_list',pred['eos'])
                    global_ev=[(v+start,k) for v,k in ev if lo<=v+start<hi]
                    line=dict(id=r['id'],window=i,start=start,end=end,owned=[lo,hi],events=global_ev,
                              config=(CONFIG if args.mode=='B' else CONFIG+'-C'),preparation_s_shared=prep,**pred)
                    out.write(json.dumps(line)+'\n');out.flush();os.fsync(out.fileno())
            print(args.mode,r['id'],len(pending),'seconds',round(time.perf_counter()-t,2),flush=True)
            del f,inputs
if __name__=='__main__':main()
