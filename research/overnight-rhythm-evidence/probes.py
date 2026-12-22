"""Train-only linear readouts on frozen, physically aligned musical features."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import sys,json,hashlib,collections,statistics,argparse
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
sys.path.insert(0,str(Path('research/retrieval-optimization-interference-audit').resolve()))
from timing import OLD,OUT,read,dump,lines
import numpy as np
import torch
from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.training import load_checkpoint
from scripts.eval_sis_arm import load_feature_cache
from common import O2
CACHE=Path('/tmp/beatllm-overnight-probe-cache')
TRAIN=Path('/disk3/jaehoon/BeatLLM-paper-release/experiments/qc_retrieval/manifests/train_250.jsonl')
ANN=Path('/disk3/jaehoon/BeatLLM-migration/checkout/external/beat-this-annotations')
N=24
FRAMES=32
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def rank(s):return hashlib.sha256(('20261223|'+s).encode()).hexdigest()
def choose(rows):
    by={}
    for r in sorted(rows,key=lambda r:rank(r['recording_id']+'|'+str(r['start_frame']))):
        by.setdefault(r['recording_id'],r)
    corp=collections.defaultdict(list)
    for rid,r in by.items():corp[r['corpus']].append(r)
    for c in corp:corp[c].sort(key=lambda r:rank(r['recording_id']))
    out=[]
    while len(out)<N and any(corp.values()):
        for c in sorted(corp):
            if corp[c] and len(out)<N:out.append(corp[c].pop(0))
    return out
def freeze():
    file=OUT/'probe_manifest.json'
    if file.exists():return json.loads(file.read_text())
    tr=[r for r in read(TRAIN) if r['split']=='train' and r['corpus'].lower()!='gtzan'
        and r['duration_s']==10 and r['downbeat_labels_available']]
    dv=[r['rows']['joint_list'] for r in read(OLD/'manifest.jsonl') if r['duration_s']==10
        and r['rows']['joint_list']['downbeat_labels_available']]
    assert not {r['recording_id'] for r in tr}&{r['recording_id'] for r in dv}
    selected={s:choose(rs) for s,rs in [('train',tr),('dev',dv)]}
    assert all(len(v)==N for v in selected.values())
    clean={}
    for s,rs in selected.items():
        clean[s]=[]
        for r in rs:
            c,n=r['recording_id'].split('/',1);ann=ANN/c/'annotations/beats'/(n+'.beats')
            assert ann.exists(),ann
            assert sha(r['feature_cache'])==r['feature_cache_sha256']
            expected=r.get('target_annotation_sha256')
            if expected:assert sha(ann)==expected
            clean[s].append(dict(id=r['recording_id'],corpus=c,start_frame=r['start_frame'],
                duration_s=10,feature_cache=r['feature_cache'],feature_sha256=r['feature_cache_sha256'],
                annotation=str(ann),annotation_sha256=sha(ann)))
    dump(file,dict(rule='24 per split, corpus round-robin then SHA256 rank, 10s only, unique recording; no outcome selection',
                   train_manifest_sha256=sha(TRAIN),**clean))
    return json.loads(file.read_text())
def cache_seal():
    CACHE.mkdir(exist_ok=True)
    expected=sha(OUT/'probe_manifest.json')
    seal=CACHE/'study_manifest.sha256'
    if seal.exists():assert seal.read_text().strip()==expected,'Stale probe cache'
    else:
        assert not list(CACHE.glob('*.npz')) or (CACHE/'manifest.sha256').exists(), 'Unsealed probe cache'
        if (CACHE/'manifest.sha256').exists():
            assert (CACHE/'manifest.sha256').read_text().split()[0]==expected
        seal.write_text(expected+'\n')
def labels(r):
    ev=[]
    for l in Path(r['annotation']).read_text().splitlines():
        p=l.split()
        if len(p)>=2:
            t=float(p[0])-r['start_frame']/50
            if 0<=t<10:ev.append((t,int(float(p[1]))==1))
    beats=np.array([t for t,b in ev]);downs=np.array([t for t,b in ev if b])
    bars=[]
    for a,b in zip(downs,downs[1:]):
        n=int(((beats>=a-1e-8)&(beats<b-1e-8)).sum())
        if 1<=n<=12:bars.append((a,b,n))
    counts=[n for _,_,n in bars]
    meter=collections.Counter(counts).most_common(1)[0][0] if counts else -1
    tempo=float(60/np.median(np.diff(beats))) if len(beats)>=2 else None
    ix=np.linspace(0,499,FRAMES,dtype=int);times=ix/50
    pos=np.full(FRAMES,-1,dtype=int);phase=np.full((FRAMES,2),np.nan);local=np.full(FRAMES,np.nan)
    change=np.full(FRAMES,np.nan)
    for j,t in enumerate(times):
        for a,b,n in bars:
            if a<=t<b:
                pos[j]=min(n,int(((beats>=a-1e-8)&(beats<=t+1e-8)).sum()))
                q=(t-a)/(b-a);phase[j]=[np.cos(2*np.pi*q),np.sin(2*np.pi*q)]
                break
        k=np.searchsorted(beats,t,side='right')-1
        if 0<=k<len(beats)-1:
            ibi=beats[k+1]-beats[k];local[j]=60/ibi
            if k>=1:change[j]=np.log(ibi/(beats[k]-beats[k-1]))
    return dict(meter=meter,tempo=tempo,bars=counts,pos=pos,phase=phase,local=local,change=change,ix=ix)
def aligned(v,t,valid,ts):
    # Nearest valid coordinate. Used for probe alignment only, never a dense peak.
    v=v[valid];t=t[valid]
    if not len(t):return np.zeros((len(ts),v.shape[-1]),np.float32)
    return v[np.abs(ts[:,None]-t[None,:]).argmin(1)]
def extract_cpu():
    man=freeze();cache_seal();torch.set_num_threads(2)
    ad=FullResolutionRhythmAdapter(llm_dim=4096).eval()
    load_checkpoint(O2,adapter=ad,mode='weights_only',strict=True,map_location='cpu')
    ad.requires_grad_(False)
    for split in ('train','dev'):
      for i,r in enumerate(man[split]):
        path=CACHE/f'{split}_{i}.npz'
        if path.exists():continue
        assert sha(r['feature_cache'])==r['feature_sha256'] and sha(r['annotation'])==r['annotation_sha256']
        lab=labels(r);f=load_feature_cache(r['feature_cache'],device='cpu');ts=lab['ix']/50
        vals=[];times=[];raw={}
        for name in ('transformer','grid','subgrid'):
            s=f.streams[name];mask=s.valid[0] if s.valid is not None else torch.ones(s.values.shape[1],dtype=torch.bool)
            t=s.times_s if s.times_s.ndim==2 else s.times_s[None]
            vals.append(s.values[:,mask].float());times.append(t[:,mask].float())
            raw[name]=aligned(s.values[0].numpy(),t[0].numpy(),mask.numpy(),ts)
        hook={}
        handle=ad.context.register_forward_pre_hook(lambda m,a:hook.update(R2=a[0][0,:500].detach()))
        with torch.inference_mode():
            z,_,_=ad(*vals,*times,subgrid_mask=torch.ones_like(times[2],dtype=torch.bool))
        handle.remove()
        timefeat=np.stack([np.sin(ts*2*np.pi),np.cos(ts*2*np.pi),ts/10],-1)
        rng=np.random.default_rng(20261223+i+(1000 if split=='dev' else 0))
        reps=dict(T=raw['transformer'],G=raw['grid'],S=raw['subgrid'],
                  R2=hook['R2'][lab['ix']].numpy(),R4=z[0,lab['ix']].numpy(),
                  time=timefeat,random=rng.standard_normal((FRAMES,64)).astype(np.float32))
        np.savez_compressed(path,**reps,**{k:v for k,v in lab.items() if k!='bars'})
        print(split,i,flush=True)
def load(split,rep):
    cache_seal();man=freeze()[split];arr=[np.load(CACHE/f'{split}_{i}.npz',allow_pickle=False) for i in range(len(man))]
    return man,np.stack([a[rep] for a in arr]),[{k:a[k] for k in ('meter','tempo','pos','phase','local','change')} for a in arr]
def ridge(x,y,xt,alpha=10):
    x=np.asarray(x,np.float64);xt=np.asarray(xt,np.float64);y=np.asarray(y,np.float64)
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-6]=1
    x=(x-mu)/sd;xt=(xt-mu)/sd;ym=y.mean(0)
    if len(x)<x.shape[1]:
        w=np.linalg.solve(x@x.T+alpha*np.eye(len(x)),y-ym)
        return (xt@x.T)@w+ym
    w=np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@(y-ym))
    return xt@w+ym
def fit():
    reps=['time','random','T','G','S','R2','R4','R4_shuffled']
    if (OUT/'qwen_probe_done.json').exists():reps+=['Q8','Q16','Q24','Q32','Q32A']
    scores=[];preds=[];frame_scores=[];frame_predictions=[]
    for rep in reps:
        source='R4' if rep=='R4_shuffled' else rep
        tr,x,y=load('train',source) if source[0]!='Q' else qload('train',source)
        dv,xt,yt=load('dev',source) if source[0]!='Q' else qload('dev',source)
        if rep=='R4_shuffled':
            order=np.random.default_rng(20261223).permutation(len(y))
            y=[y[i] for i in order]
        # Crop pooling has no access to annotation-selected sites.
        pool=lambda a:np.concatenate([a.mean(1),a.std(1)],axis=-1)
        xp=pool(x);tp=pool(xt)
        for target in ('tempo','meter'):
            valid=[i for i,v in enumerate(y) if v[target] is not None and v[target]>0]
            test=[i for i,v in enumerate(yt) if v[target] is not None and v[target]>0]
            if not valid or not test:continue
            yy=np.array([y[i][target] for i in valid]);gold=np.array([yt[i][target] for i in test])
            if target=='meter':
                classes=np.arange(1,13);pr=ridge(xp[valid],np.eye(12)[yy.astype(int)-1],tp[test]).argmax(1)+1
                prior=np.bincount(yy.astype(int)).argmax()
                score=dict(accuracy=float(np.mean(pr==gold)),balanced_accuracy=float(np.mean([np.mean(pr[gold==c]==c) for c in np.unique(gold)])),
                           prior_accuracy=float(np.mean(gold==prior)),always_four=float(np.mean(gold==4)),
                           nonfour_accuracy=float(np.mean(pr[gold!=4]==gold[gold!=4])) if np.any(gold!=4) else None)
            else:
                pr=ridge(xp[valid],yy,tp[test]);score=dict(mae=float(np.mean(abs(pr-gold))),within_051=float(np.mean(abs(pr-gold)<=.51)),
                       prior_mae=float(np.mean(abs(np.median(yy)-gold))))
            scores.append(dict(rep=rep,target=target,n=len(test),**score))
            preds.extend(dict(rep=rep,target=target,id=dv[i]['id'],prediction=float(p),gold=float(g)) for i,p,g in zip(test,pr,gold))
        if rep=='Q32A':continue
        for target in ('pos','phase','local','change'):
            yy=np.stack([v[target] for v in y]);gg=np.stack([v[target] for v in yt])
            if target=='pos':valid=yy>0;test=gg>0
            else:
                valid=np.isfinite(yy);test=np.isfinite(gg)
                if target=='phase':valid=valid.all(-1);test=test.all(-1)
            if not valid.any() or not test.any():continue
            if target=='pos':
                yy=np.eye(12)[np.clip(yy-1,0,11)];pred=ridge(x[valid],yy[valid],xt[test]).argmax(1)+1
                score=dict(accuracy=float(np.mean(pred==gg[test])))
            else:
                pred=ridge(x[valid],yy[valid],xt[test])
                if target=='phase':
                    diff=np.arctan2(pred[:,1],pred[:,0])-np.arctan2(gg[test][:,1],gg[test][:,0])
                    score=dict(circular_mae_cycles=float(np.mean(abs(np.angle(np.exp(1j*diff))))/(2*np.pi)))
                else:score=dict(mae=float(np.mean(abs(pred-gg[test]))))
            scores.append(dict(rep=rep,target=target,n=int(test.sum()),unit='sampled_frames',**score))
            site_rows,site_ix=np.where(test)
            for ii,jj,pp in zip(site_rows,site_ix,pred):
                gg0=gg[ii,jj]
                frame_predictions.append(dict(rep=rep,target=target,id=dv[ii]['id'],site=int(jj),
                    prediction=np.asarray(pp).tolist(),gold=np.asarray(gg0).tolist()))
            if target=='pos':err=(pred!=gg[test]).astype(float)
            elif target=='phase':err=abs(np.angle(np.exp(1j*diff)))/(2*np.pi)
            else:err=abs(pred-gg[test])
            for i in sorted(set(site_rows.tolist())):
                e=err[site_rows==i]
                frame_scores.append(dict(rep=rep,target=target,id=dv[i]['id'],n=len(e),mean_error=float(e.mean())))
        print('fit',rep,flush=True)
    dump(OUT/'probe_metrics.json',scores);lines(OUT/'probe_crop_predictions.jsonl',preds)
    lines(OUT/'probe_frame_recordings.jsonl',frame_scores)
    lines(OUT/'probe_frame_predictions.jsonl',frame_predictions)
    groups=collections.defaultdict(dict)
    for r in frame_scores:groups[r['rep'],r['target']][r['id']]=r['mean_error']
    from timing import paired
    contrasts={}
    for (rep,target),v in groups.items():
        base=groups['time',target];ids=sorted(set(v)&set(base))
        contrasts[rep+'|'+target]=paired([base[i]-v[i] for i in ids]) if ids else None
    dump(OUT/'probe_frame_contrasts.json',contrasts)
def qload(split,rep):
    man=freeze()[split];xs=[];ys=[]
    for i in range(len(man)):
        with np.load(CACHE/f'{split}_{i}.npz',allow_pickle=False) as a:
            ys.append({k:a[k] for k in ('meter','tempo','pos','phase','local','change')})
        with np.load(CACHE/f'q_{split}_{i}.npz',allow_pickle=False) as a:
            assert str(a['config'])=='v1-qwen-c202236-o2-250-probe-manifest-fixed-prompt'
            v=a[rep].astype(np.float32)
            xs.append(np.repeat(v[None],FRAMES,axis=0) if rep=='Q32A' else v)
    return man,np.stack(xs),ys
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','extract','fit']);a=p.parse_args()
    {'freeze':freeze,'extract':extract_cpu,'fit':fit}[a.action]()
