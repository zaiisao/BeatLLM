"""Frozen Qwen frame probes and free-answer causal sensitivity controls."""
import sys,json,os,hashlib,dataclasses,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from probes import freeze,CACHE,FRAMES,sha,cache_seal
from latent import lookup,features
from beatllm.encoders.base import FeatureStream
from beatllm.representations.temporal import timestamp_token_ids
from timing import OUT,OLD,dump,lines
import numpy as np
CONFIG='v1-qwen-c202236-o2-250-probe-manifest-fixed-prompt'
def position_map(f,b,cfg,ix):
    n=int(round(f.duration_s*50))
    frame=np.arange(n,dtype=np.float64)/50
    lens=[len(timestamp_token_ids(b.tokenizer,i,cfg)) for i in range(n)]
    anchors=np.repeat(frame,lens)
    aux=[]
    for name in ('grid','subgrid'):
        s=f.streams[name];t=s.times_s[0] if s.times_s.ndim==2 else s.times_s
        m=s.valid[0] if s.valid is not None else torch.ones_like(t,dtype=torch.bool)
        aux.extend(t[m].cpu().double().tolist())
    aux=np.asarray([t for t in aux if -1e-6<=t<n/50-1e-9])
    coords=np.r_[anchors,frame,aux];order=np.argsort(coords,kind='stable')
    inverse=np.empty(len(order),dtype=int);inverse[order]=np.arange(len(order))
    return inverse[len(anchors)+ix]
def layers(model,a,b,cfg):
    man=freeze();cache_seal();torch.set_num_threads(2)
    language=b.model.model.language_model
    assert len(language.layers)==32
    for split in ('train','dev'):
      for i,r in enumerate(man[split]):
        path=CACHE/f'q_{split}_{i}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as cached:assert str(cached['config'])==CONFIG
            continue
        assert sha(r['feature_cache'])==r['feature_sha256']
        f=load_feature_cache(r['feature_cache'],device='cuda:0')
        ix=np.linspace(0,499,FRAMES,dtype=int)
        positions=position_map(f,b,cfg,ix)
        fl,ft,al,at=model.adapter_inputs(f)
        m=interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)
        # Same generic prompt for every crop, no answer or target-selected sites.
        ids=b.chat_ids([dict(role='user',content='List every beat and downbeat in this excerpt with its timestamp and type (B or DB).')],enable_thinking=False,add_generation_prompt=True)
        inp=compose_question_embeddings(m,ids,b.embedding_layer)
        pos=torch.as_tensor(positions,device=inp.device)
        assert torch.equal(m[0,pos].to(fl.dtype),fl[torch.as_tensor(ix,device=fl.device)])
        got={};handles=[]
        def hook(name):
            def fn(mod,args,out):
                v=out[0] if isinstance(out,tuple) else out
                if hasattr(v,'last_hidden_state'):v=v.last_hidden_state
                got[name]=(v[0,-1] if name=='Q32A' else v[0].index_select(0,pos)).float().cpu().numpy().astype(np.float16)
            return fn
        for name,j in [('Q8',7),('Q16',15),('Q24',23)]:
            handles.append(language.layers[j].register_forward_hook(hook(name)))
        handles.append(language.register_forward_hook(hook('Q32')))
        handles.append(language.register_forward_hook(hook('Q32A')))
        try:
            clear_rotary_state(b)
            b.model.model(inputs_embeds=inp,attention_mask=torch.ones(inp.shape[:2],device=inp.device,dtype=torch.long),use_cache=False,return_dict=True)
        finally:
            for h in handles:h.remove()
        assert set(got)=={'Q8','Q16','Q24','Q32','Q32A'}
        tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**got,config=np.array(CONFIG));tmp.replace(path)
        print('layers',split,i,flush=True)
    dump(OUT/'qwen_probe_done.json',dict(config=CONFIG,manifest_sha256=sha(OUT/'probe_manifest.json'),train=24,dev=24,
        layers=[8,16,24,32],pre_answer='Q32A',note='Frame-token sites, generic joint prompt; float16 temporary representations outside Git.'))
def edit(f,condition,donor,lk,seed):
    if condition=='actual':return f,{}
    if condition=='different_full':return donor,dict(all_streams_replaced=True)
    streams={n:FeatureStream(s.values.clone(),s.times_s,s.valid,n,s.metadata) for n,s in f.streams.items()}
    if condition=='zero_music':
        for s in streams.values():s.values.zero_()
        return dataclasses.replace(f,streams=streams),dict(all_streams_zero=True)
    s=streams['subgrid'];mask=s.valid[0].bool();x=s.values[0,mask,:280].double()
    before=x.clone()
    bs,ds,hit,db=lk
    if condition=='shuffle_subgrid':
        gen=torch.Generator(device='cpu').manual_seed(seed)
        x=x[torch.randperm(len(x),generator=gen).to(x.device)]
    else:
        dv=donor.streams['subgrid'];dm=dv.valid[0].bool();v=dv.values[0,dm,:280].double()
        hit_t=torch.as_tensor(hit,device=v.device)
        weight=v[:,hit_t].sum(-1)
        dmeter_full=torch.as_tensor(ds[:,0]-1,device=v.device)
        one=torch.nn.functional.one_hot(dmeter_full,num_classes=7).double()
        q=((v@one)*weight[:,None]).sum(0);q=q/q.sum().clamp_min(1e-15)
        # State index d*10+b. Keep recipient P(b) and P(phase_D|T_D,b).
        ar=x.reshape(-1,28,10);bm=ar.sum(1,keepdim=True)
        dmeter=dmeter_full[::10]
        phase=ar.clone()
        for k in range(7):
            sel=dmeter==k;v0=ar[:,sel,:]+1e-15
            phase[:,sel,:]=v0/v0.sum(1,keepdim=True)
        x=(phase*q[dmeter][None,:,None]*bm).reshape(-1,280)
        assert torch.allclose(x.reshape(-1,28,10).sum(1),bm[:,0],atol=1e-6)
    s.values[0,mask,:280]=x.to(s.values.dtype)
    h=torch.as_tensor(hit,device=x.device);dh=torch.as_tensor(db,device=x.device)
    checks=dict(mean_abs_beat_mass_change=float(abs(x[:,h].sum(-1)-before[:,h].sum(-1)).mean()),
      mean_abs_downbeat_mass_change=float(abs(x[:,dh].sum(-1)-before[:,dh].sum(-1)).mean()),
      max_mass_error=float(abs(x.sum(-1)-1).max()),hidden_channels_unchanged=True,
      off_distribution='Joint marginal edited without matching Transformer, Grid or hidden channels.')
    return dataclasses.replace(f,streams=streams),checks
def qa(model,a,b,cfg):
    man=freeze();by={r['id']:r for r in man['dev']};plan=json.loads((OUT/'qa_plan.json').read_text())
    assert plan['manifest_sha256']==sha(OUT/'probe_manifest.json')
    lk=lookup();path=OUT/'qa_raw.jsonl';old=read(path) if path.exists() else []
    qconfig=hashlib.sha256((sha(OUT/'qa_plan.json')+sha(OUT/'qa_synthetic_plan.json')+CONFIG).encode()).hexdigest()
    assert all(r.get('config')==qconfig for r in old)
    done={(r['id'],r['condition'],r['task']) for r in old};assert len(done)==len(old)
    recipients={r['id']:r for r in plan['recipients']}
    synthetic=json.loads((OUT/'qa_synthetic_plan.json').read_text())
    assert synthetic['base_plan_sha256']==sha(OUT/'qa_plan.json')
    syn={r['id']:r for r in synthetic['recipients']}
    with path.open('a') as out:
      for rid,r in by.items():
        conditions=['actual']+(plan['conditions'][1:]+['synthetic_different','synthetic_same'] if rid in recipients else [])
        for cond in conditions:
            if all((rid,cond,t) in done for t in ('tempo','bars')):continue
            donor_id=None
            if cond in ('synthetic_different','synthetic_same'):
                donor_id=syn[rid]['donors']['different' if cond=='synthetic_different' else 'same']
                if donor_id is None:continue
            if cond in ('different_full','different_marginal','same_marginal'):
                typ='same' if cond=='same_marginal' else 'different'
                donor_id=recipients[rid]['donors'][typ]
                if donor_id is None:continue
            f=load_feature_cache(r['feature_cache'],device='cuda:0')
            donor=load_feature_cache(by[donor_id]['feature_cache'],device='cuda:0') if donor_id else None
            sf,checks=edit(f,cond,donor,lk,20261223+list(by).index(rid))
            fl,ft,al,at=model.adapter_inputs(sf)
            music=interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)
            for task,q in plan['prompts'].items():
                if (rid,cond,task) in done:continue
                qids=b.chat_ids([dict(role='user',content=q)],enable_thinking=False,add_generation_prompt=True)
                inp=compose_question_embeddings(music,qids,b.embedding_layer)
                pred=batch(b,[inp],128)[0]
                out.write(json.dumps(dict(id=rid,condition=cond,task=task,donor_id=donor_id,checks=checks,config=qconfig,**pred))+'\n')
                out.flush();os.fsync(out.fileno())
            print('qa',rid,cond,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['layers','qa'],required=True);args=p.parse_args()
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    with torch.inference_mode():
        (layers if args.mode=='layers' else qa)(model,a,b,cfg)
if __name__=='__main__':main()
