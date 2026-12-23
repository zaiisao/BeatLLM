"""Compare projected streams and reuse the historical train only ridge readouts."""
from run import *
from timing import lines,dump
import numpy as np
import torch.nn.functional as F
from statistics import mean,median
PC=Path('/tmp/beatllm-overnight-probe-cache')
PRE=Path('experiments/overnight_rhythm_evidence')
def ar(t):return t.float().numpy()
def geom(a,b):
 if a.shape!=b.shape:return dict(aligned=False,shapes=[list(a.shape),list(b.shape)])
 if not len(a):return dict(aligned=True,n=0)
 a=a.float();b=b.float();delta=(a-b).abs()
 cos=F.cosine_similarity(a,b,dim=-1)
 return dict(aligned=True,n=len(a),cosine=float(cos.mean()),mae=float(delta.mean()),max=float(delta.max()),
   norm_a=float(a.norm(dim=-1).mean()),norm_b=float(b.norm(dim=-1).mean()),exact=bool(torch.equal(a,b)))
def fit(x,y):
 x=np.asarray(x,np.float64);y=np.asarray(y,np.float64);mu=x.mean(0);sd=x.std(0);sd[sd<1e-6]=1
 x=(x-mu)/sd;ym=y.mean(0)
 w=np.linalg.solve(x@x.T+10*np.eye(len(x)),y-ym)
 return lambda z: ((np.asarray(z,np.float64)-mu)/sd @ x.T)@w+ym
def labels(rid,j):
 g=GOLD[rid];beats=np.array([t for t,k in g]);downs=np.array([t for t,k in g if k=='DB'])
 bars=[(a,b,int(((beats>=a-1e-8)&(beats<b-1e-8)).sum())) for a,b in zip(downs,downs[1:])]
 bars=[(a,b,n) for a,b,n in bars if 1<=n<=12]
 ix=np.linspace(0,249,32,dtype=int);times=5*j+ix/50
 pos=np.zeros(32,dtype=int)
 for i,t in enumerate(times):
  for a,b,n in bars:
   if a<=t<b:pos[i]=min(n,int(((beats>=a-1e-8)&(beats<=t+1e-8)).sum()));break
 counts=[n for a,b,n in bars if a>=5*j-1e-8 and b<=5*j+5+1e-8]
 meter=collections.Counter(counts).most_common(1)[0][0] if counts else -1
 return ix,pos,meter
def main():
 torch.set_num_threads(2)
 pm=json.loads((PRE/'probe_manifest.json').read_text())
 assert (PC/'study_manifest.sha256').read_text().strip()==sha(PRE/'probe_manifest.json')
 assert not {r['id'] for r in pm['train']}&{r['recording_id'] for r in PANEL}
 tr=[np.load(PC/f'train_{i}.npz',allow_pickle=False) for i in range(24)]
 xx=np.stack([v['R4'] for v in tr]);yy=np.stack([v['pos'] for v in tr]);valid=yy>0
 posfit=fit(xx[valid],np.eye(12)[np.clip(yy[valid]-1,0,11)])
 meters=np.array([int(v['meter']) for v in tr]);mi=meters>0
 pool=lambda a:np.concatenate([a.mean(1),a.std(1)],-1)
 meterfit=fit(pool(xx)[mi],np.eye(12)[meters[mi]-1])
 # Reproduce historical R4 held-out frame predictions to verify the readout.
 dv=[np.load(PC/f'dev_{i}.npz',allow_pickle=False) for i in range(24)]
 xt=np.stack([v['R4'] for v in dv]);pold=posfit(xt.reshape(-1,xt.shape[-1])).argmax(-1).reshape(24,32)+1
 old={(r['id'],r['site']):r['prediction'] for r in read(PRE/'probe_frame_predictions.jsonl') if r['rep']=='R4' and r['target']=='pos'}
 mismatches=sum(pold[i,j]!=old[(pm['dev'][i]['id'],j)] for i in range(24) for j in range(32) if (pm['dev'][i]['id'],j) in old)
 assert mismatches==0,mismatches
 gs=[];ps=[]
 for r in PANEL:
  z=proj(r['id']);f=load_feature_cache(r['cache'],device='cpu')
  for j in range(6):
   base=z['local'][j];ix,yp,ym=labels(r['id'],j)
   choices={'D0':base,'D1':z['globalp'][j]}
   for k,v in z['extra'].items():choices[k]=v[j]
   # Auxiliary order is Grid then Subgrid, with separate valid coordinates.
   grid=f.streams['grid'];t=grid.times_s[0] if grid.times_s.ndim==2 else grid.times_s
   mask=grid.valid[0] if grid.valid is not None else torch.ones_like(t,dtype=torch.bool)
   ng=int((mask&(t>=5*j-1e-6)&(t<5*j+5-1e-6)).sum())
   for name,p in choices.items():
    if name!='D0':
     aligned=base[3].shape==p[3].shape and torch.allclose(base[3],p[3],atol=1e-5,rtol=0)
     parts={'frame':geom(base[0],p[0]),'boundary':geom(torch.cat((base[0][:25],base[0][-25:])),torch.cat((p[0][:25],p[0][-25:]))),
       'interior':geom(base[0][25:-25],p[0][25:-25])}
     if aligned:
      parts.update(grid=geom(base[2][:ng],p[2][:ng]),subgrid=geom(base[2][ng:],p[2][ng:]))
     gs.append(dict(id=r['id'],block=j,condition=name,aux_times_aligned=bool(aligned),parts=parts))
    x=ar(p[0][ix]);ypred=posfit(x).argmax(-1)+1
    mpred=int(meterfit(np.concatenate([x.mean(0),x.std(0)])[None]).argmax(-1)[0]+1)
    good=yp>0
    ps.append(dict(id=r['id'],block=j,condition=name,position_gold=yp.tolist(),position_pred=ypred.tolist(),
      position_accuracy=float(np.mean(ypred[good]==yp[good])) if good.any() else None,meter_gold=ym,meter_pred=mpred))
 lines(D/'geometry.jsonl',gs);lines(D/'probe_predictions.jsonl',ps)
 out={}
 for name in ('D0','D1','D2','D3','D4'):
  rows=[r for r in ps if r['condition']==name and r['block']==0]
  out[name]=dict(n=len(rows),position_accuracy=avg([r['position_accuracy'] for r in rows]),
    meter_accuracy=avg([r['meter_pred']==r['meter_gold'] for r in rows if r['meter_gold']>0]))
 dump(D/'representation_summary.json',dict(opening=out,historical_R4_prediction_mismatches=int(mismatches),
  note='Same historical alpha 10 ridge fit reconstructed from the original 24 train crops, applied to quantized projected frame embeddings. Complete-bar labels only. No adapter updates.'))
def avg(v):
 v=[x for x in v if x is not None];return mean(v) if v else None
if __name__=='__main__':main()
