"""Surrounding adapter context with target relative time features held fixed."""
from run import *
from representations import PC,fit,labels,ar
import numpy as np
def surrounding(model,f,j):
 lo=max(0,5*j-1);hi=min(30,5*j+6);start=5*j
 vals=[];times=[]
 for name in ('transformer','grid','subgrid'):
  s=f.streams[name];t=s.times_s[0] if s.times_s.ndim==2 else s.times_s
  valid=s.valid[0] if s.valid is not None else torch.ones_like(t,dtype=torch.bool)
  take=valid&(t>=lo-1e-6)&(t<hi-1e-6)
  vals.append(s.values[:,take].float());times.append((t[take]-start)[None].float())
 z,_,_=model.adapter(*vals,*times,subgrid_mask=torch.ones_like(times[2],dtype=torch.bool))
 n=vals[0].shape[1];fl=z[0,:n];ft=times[0][0];al=z[0,n:];at=torch.cat((times[1][0],times[2][0]))
 fm=(ft>=-1e-6)&(ft<5-1e-6);am=(at>=-1e-6)&(at<5-1e-6)
 return fl[fm],ft[fm].clamp_min(0),al[am],at[am].clamp_min(0)
def main():
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 path=D/'surround_raw.jsonl';source=hashlib.sha256((config()+sha(Path(__file__))+sha(Path(__file__).with_name('run.py'))+sha(Path(__file__).with_name('core.py'))).encode()).hexdigest()
 old=read(path) if path.exists() else [];assert all(r['config']==source for r in old)
 done={r['key'] for r in old};assert len(done)==len(old)
 tr=[np.load(PC/f'train_{i}.npz',allow_pickle=False) for i in range(24)]
 tx=np.stack([v['R4'] for v in tr]);ty=np.stack([v['pos'] for v in tr]);ok=ty>0
 readout=fit(tx[ok],np.eye(12)[np.clip(ty[ok]-1,0,11)])
 with torch.inference_mode():
  for rid in SMOKE:
   f=load_feature_cache(BY[rid]['cache'],device='cuda:0')
   for j in (0,2,5):
    key=f'{rid}|{j}|D4c'
    if key in done:continue
    p=pack(surrounding(model,f,j));v,k=l.block(p,0)
    q,ids=l.question(QUEST['joint_list']);x=torch.cat((v,q),1)
    m=torch.ones(x.shape[:2],device=x.device,dtype=torch.long)
    ix,yp,_=labels(rid,j);pred=readout(ar(p[0][ix])).argmax(-1)+1;valid=yp>0
    base=proj(rid)['local'][j]
    diff=dict(frame_mae=float((p[0].float()-base[0].float()).abs().mean()),
      aux_aligned=bool(p[3].shape==base[3].shape and torch.allclose(p[3],base[3],atol=1e-5,rtol=0)))
    result,_=measure(b,x,m,positions(m),v.shape[1]-1,local_events(rid,j),'joint_list')
    append(path,dict(key=key,config=source,id=rid,block=j,condition='D4c',task='joint_list',
      probe_position_accuracy=float(np.mean(pred[valid]==yp[valid])) if valid.any() else None,
      layout=dict(target_sha=digest_tensor(v),question_sha=digest_tensor(ids),**diff),**result))
    print(key,flush=True)
if __name__=='__main__':main()
