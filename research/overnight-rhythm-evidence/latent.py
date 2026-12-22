"""Audit joint-state semantics and independent human-label alignment."""
import sys,json,math,collections,statistics
from pathlib import Path
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from probes import freeze,labels,ANN,sha
from timing import *
import numpy as np
import torch
UP='/disk3/jaehoon/BeatLLM-migration/checkout/external/explore-this'
def state(i):
    m=int((math.sqrt(8*i+1)-1)//2)+1
    return m,i-(m-1)*m//2+1
def lookup():
    sys.path.insert(0,UP)
    from explore_this.model.grid_space_embedding import get_state,get_index
    ix=torch.arange(280);b=ix%10;d=ix//10
    bs=get_state(b).numpy();ds=get_state(d).numpy()
    assert np.array_equal(bs,np.array([state(i%10) for i in range(280)]))
    assert np.array_equal(ds,np.array([state(i//10) for i in range(280)]))
    assert torch.equal(get_index(torch.from_numpy(bs)),b)
    assert torch.equal(get_index(torch.from_numpy(ds)),d)
    hot=np.eye(280);bm=hot@np.eye(4)[bs[:,0]-1];dm=hot@np.eye(7)[ds[:,0]-1]
    assert np.allclose(bm.sum(1),1) and np.allclose(dm.sum(1),1)
    hit=(bs[:,1]==1);db=hit&(ds[:,1]==1)
    return bs,ds,hit,db
def features(path,lk):
    bs,ds,hit,db=lk
    with np.load(path,allow_pickle=False) as z:
        valid=z['subgrid__valid'][0].astype(bool);v=z['subgrid__values'][0,valid,:280].astype(float)
        ts=z['subgrid__times_s'][0,valid].astype(float)
        gt=z['grid__times_s'][0].astype(float);grid=z['grid__values'][0].astype(float)
    assert np.all(v>=-1e-6) and np.allclose(v.sum(1),1,atol=2e-5)
    def marg(keys,classes):return v@np.eye(classes)[keys-1]
    return dict(t=ts,p=v,beat=v[:,hit].sum(1),db=v[:,db].sum(1),
        tb=marg(bs[:,0],4),pb=marg(bs[:,1],4),td=marg(ds[:,0],7),pd=marg(ds[:,1],7),
        grid_t=gt,grid_bpm=np.exp(grid[:,-3])*60,grid_change=grid[:,-2],grid_reliable=grid[:,-1])
def human(r,d):
    c,n=r['recording_id'].split('/',1);p=ANN/c/'annotations/beats'/(n+'.beats')
    assert sha(p)==r['target_annotation_sha256']
    ev=[]
    for line in p.read_text().splitlines():
        z=line.split()
        if len(z)>=2:
            t=float(z[0])-r['start_frame']/50
            if 0<=t<d:ev.append((t,int(float(z[1]))==1))
    return ev
def ap(y,p):
    if not y.any():return None
    order=np.argsort(-p,kind='stable');ys=y[order];return float((np.cumsum(ys)[ys]/(np.flatnonzero(ys)+1)).mean())
def entropy(p):return float(-(p*np.log(p.clip(1e-12))).sum(1).mean()) if len(p) else None
def measure(r,d,lk):
    f=features(r['feature_cache'],lk);ev=human(r,d);t=f['t'];beats=np.array([x for x,b in ev]);downs=np.array([x for x,b in ev if b])
    nearest=lambda a:np.min(abs(t[:,None]-a[None,:]),axis=1) if len(a) else np.full(len(t),np.inf)
    by=nearest(beats)<=.020000001;dy=nearest(downs)<=.020000001
    fullbars=[]
    for a,b in zip(downs,downs[1:]):
        count=int(((beats>=a-1e-9)&(beats<b-1e-9)).sum())
        if 1<=count<=7:fullbars.append((a,b,count))
    meter_gold=[];meter_pred=[];pos_gold=[];pos_pred=[]
    # Meter/position are scored only at annotated beats in complete bars.
    for a,b,n in fullbars:
        bt=beats[(beats>=a-1e-9)&(beats<b-1e-9)]
        for k,x in enumerate(bt):
            j=int(abs(t-x).argmin()) if len(t) else -1
            if j<0 or abs(t[j]-x)>.020000001:continue
            p=f['p'][j,lk[2]];ds=lk[1][lk[2]]
            if p.sum()<=1e-12:continue
            md=np.bincount(ds[:,0]-1,weights=p,minlength=7).argmax()+1
            pd=np.bincount(ds[:,1]-1,weights=p,minlength=7).argmax()+1
            meter_gold.append(n);meter_pred.append(int(md));pos_gold.append(k+1);pos_pred.append(int(pd))
    # Grid beat-frequency feature is a model estimate, not an independent label.
    gt=[];gp=[];gc=[];gcp=[]
    for j,x in enumerate(f['grid_t']):
        k=np.searchsorted(beats,x,side='right')-1
        if 0<=k<len(beats)-1:
            gt.append(60/(beats[k+1]-beats[k]));gp.append(f['grid_bpm'][j])
            if k>=1:
                gc.append(np.log((beats[k+1]-beats[k])/(beats[k]-beats[k-1])))
                gcp.append(f['grid_change'][j])
    return dict(id=r['recording_id'],duration_s=d,corpus=r['corpus'],valid_subgrid_frames=len(t),total_frames=d*50,
      beat_positives=int(by.sum()),downbeat_positives=int(dy.sum()),beat_ap=ap(by,f['beat']),downbeat_ap=ap(dy,f['db']),
      joint_entropy=entropy(f['p']),marginal_entropy={k:entropy(f[k]) for k in ('tb','pb','td','pd')},
      complete_bar_counts=[v[2] for v in fullbars],meter_gold=meter_gold,meter_pred=meter_pred,
      position_gold=pos_gold,position_pred=pos_pred,
      grid_n=len(gt),grid_bpm_mae=float(np.mean(abs(np.array(gp)-gt))) if gt else None,
      grid_log_change_mae=float(np.mean(abs(np.array(gcp)-np.array(gc)))) if gc else None,
      grid_reliable_fraction=float(f['grid_reliable'].mean()))
def main():
    lk=lookup();rows=read(OLD/'manifest.jsonl');results=[];stability=[]
    for r in rows:
        d=r['duration_s'];z=r['rows']['joint_list'];results.append(dict(id=r['id'],**{k:v for k,v in measure(z,d,lk).items() if k!='id'}))
    by={(r['duration_s'],r['recording_id']):r for r in rows}
    for (d,rid),r in by.items():
        if d==5:continue
        short=by[5,rid]['rows']['joint_list'];long=r['rows']['joint_list']
        if short['start_frame']!=long['start_frame']:
            stability.append(dict(id=r['id'],status='different_start'));continue
        a=features(short['feature_cache'],lk);b=features(long['feature_cache'],lk)
        ix=np.array([np.argmin(abs(b['t']-v)) for v in a['t']])
        keep=abs(b['t'][ix]-a['t'])<1e-5
        row=dict(id=r['id'],status='ok',shared=int(keep.sum()),short_valid=len(a['t']))
        for k in ('beat','db','tb','pb','td','pd'):
            x=a[k][keep];y=b[k][ix[keep]]
            row[k+'_mae']=float(np.mean(abs(x-y))) if x.size else None
        stability.append(row)
    lines(OUT/'latent_recordings.jsonl',results);lines(OUT/'latent_stability.jsonl',stability)
    summary={}
    for d in (5,10,20,30):
        rs=[r for r in results if r['duration_s']==d]
        z={'n':len(rs),'valid_fraction':sum(r['valid_subgrid_frames'] for r in rs)/(len(rs)*d*50)}
        for k in ('beat_ap','downbeat_ap','joint_entropy','grid_bpm_mae','grid_log_change_mae','grid_reliable_fraction'):
            vals=[r[k] for r in rs if r[k] is not None];z[k]=statistics.mean(vals) if vals else None
        for k in ('meter','position'):
            g=[v for r in rs for v in r[k+'_gold']];p=[v for r in rs for v in r[k+'_pred']]
            z[k]=dict(n=len(g),accuracy=float(np.mean(np.array(g)==p)) if g else None,
              always_four=float(np.mean(np.array(g)==4)) if g else None,
              class_counts=dict(collections.Counter(g)))
        summary[str(d)]=z
    dump(OUT/'latent_summary.json',summary)
if __name__=='__main__':main()
