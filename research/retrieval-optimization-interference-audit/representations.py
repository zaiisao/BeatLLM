"""Historical frame-aligned probe methodology, with matched fixed and refitted linear probes."""
import argparse, dataclasses, json, math
import numpy as np
from common import *
from bundles import read
from gradients import clear_rope
from beatllm.representations.temporal import timestamp_token_ids
from scripts.eval_sis_arm import load_feature_cache

def alter(f,mode,donor=None):
    streams={}
    for name,s in f.streams.items():
        v=s.values.clone()
        valid=s.valid[0] if s.valid is not None else torch.ones(v.shape[1],dtype=torch.bool,device=v.device)
        ix=torch.where(valid)[0]
        if mode=='time_only' or mode=='zero_'+name:v[:,ix]=0
        elif mode=='shuffle':
            rng=torch.Generator(device='cpu').manual_seed(183+len(ix))
            perm=torch.randperm(len(ix),generator=rng).to(ix.device)
            v[:,ix]=v[:,ix[perm]]
        elif mode=='donor':
            d=donor.streams[name]
            mask=d.valid[0] if d.valid is not None else torch.ones(d.values.shape[1],dtype=torch.bool,device=v.device)
            src=d.values[:,mask]
            take=torch.linspace(0,src.shape[1]-1,len(ix),device=v.device).round().long()
            v[:,ix]=src[:,take]
        streams[name]=dataclasses.replace(s,values=v)
    return dataclasses.replace(f,streams=streams)
def stream_values(f):
    vals=[];times=[]
    for name in ('transformer','grid','subgrid'):
        s=f.streams[name]; mask=s.valid[0] if s.valid is not None else torch.ones(s.values.shape[1],dtype=torch.bool,device=s.values.device)
        vals.append(s.values[:,mask].float())
        t=s.times_s if s.times_s.ndim==2 else s.times_s[None]
        times.append(t[:,mask].float())
    return vals,times
def extract(model,a,b,cfg,f,r):
    vals,times=stream_values(f);n=vals[0].shape[1]; device=vals[0].device
    captured={}
    def hook(mod,inp,out):captured['context']=out
    handles=[a.context.register_forward_hook(hook)]
    for j,layer in enumerate(a.context.layers):
        def layer_hook(mod,inp,out,j=j):captured['layer'+str(j)]=out
        handles.append(layer.register_forward_hook(layer_hook))
    try:fl,ft,al,at=model.adapter_inputs(f)
    finally:
        for h in handles:h.remove()
    ix=torch.linspace(0,n-1,min(n,128),device=device).round().long()
    res={'R3':captured['context'][0,:n].index_select(0,ix),'R4':fl.index_select(0,ix)}
    for j in range(len(a.context.layers)):
        res['R3_L'+str(j)]=captured['layer'+str(j)][0,:n].index_select(0,ix)
    chunks=vals[0].split(a.transformer_layer_dim,dim=-1)
    xt=torch.cat([norm(c) for norm,c in zip(a.transformer_layer_norms,chunks)],dim=-1)
    projs=[a.transformer_proj(xt),a.grid_proj(vals[1]),a.subgrid_proj(vals[2])]
    for j,(name,v,t) in enumerate(zip(('T','G','S'),projs,times)):
        nearest=(ft.index_select(0,ix)[:,None]-t[0][None,:]).abs().argmin(dim=1)
        res['R0_'+name]=vals[j][0,nearest]
        res['R1_'+name]=v[0,nearest]+a.stream_embedding.weight[j]
    x=projs[0]+a.stream_embedding.weight[0]
    freq=torch.exp(torch.linspace(0,-8,16,device=device,dtype=x.dtype))
    phase=times[0].unsqueeze(-1)*freq*(2*torch.pi)
    res['R2']=(x+a.time_projection(torch.cat([phase.sin(),phase.cos()],dim=-1)))[0].index_select(0,ix)
    groups=[timestamp_token_ids(b.tokenizer,i,cfg) for i in range(n)]
    anchor_times=np.repeat(np.arange(n,dtype=np.float64)/50,[len(g) for g in groups])
    aux=at.detach().cpu().double().numpy()
    aux=aux[(aux>=-1e-6)&(aux<float(f.duration_s)-1e-9)]
    coords=np.concatenate([anchor_times,np.arange(n,dtype=np.float64)/50,aux])
    typ=np.concatenate([np.zeros(len(anchor_times),int),np.ones(n,int),np.full(len(aux),2)])
    order=np.argsort(coords,kind='stable')
    pos=np.flatnonzero(typ[order]==1)
    framepos=torch.tensor(pos,device=device).index_select(0,ix)
    musical=interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)
    ids=b.chat_ids([{'role':'user','content':'List every beat and downbeat in this excerpt with its timestamp and type (B or DB).'}],enable_thinking=False,add_generation_prompt=True)
    inp=compose_question_embeddings(musical,ids,b.embedding_layer);clear_rope(b)
    layers=int(getattr(b.model.config,'num_hidden_layers',None) or b.model.config.text_config.num_hidden_layers)
    o=b.model(inputs_embeds=inp,output_hidden_states=True,use_cache=False,return_dict=True)
    for key,l in zip(('R5','R6','R7','R8','R9'),(0,layers//4,layers//2,3*layers//4,layers)):
        res[key]=o.hidden_states[l][0].index_select(0,framepos)
    sample=ix.cpu().numpy()
    ys=[]
    for ev in (r['beats'],r['downbeats']):
        y=np.zeros(n,np.float32)
        for z in ev:y[max(0,z-1):min(n,z+2)]=1
        ys.append(y[sample])
    return {k:v.float().cpu().numpy() for k,v in res.items()},np.stack(ys,axis=1)
def geometry(x):
    x=x.astype(np.float64); xc=x-x.mean(axis=0); gram=xc@xc.T
    ev=np.maximum(np.linalg.eigvalsh(gram),0);p=ev/(ev.sum()+1e-30)
    return {'rms':float(np.sqrt(np.mean(x*x))),'mean_norm':float(np.linalg.norm(x,axis=1).mean()),
       'effective_rank':float(np.exp(-np.sum(p[p>0]*np.log(p[p>0])))),
       'top_variance_fraction':float(p.max())}
def fit(x,y):
    mu=x.mean(0);sd=x.std(0)+1e-6;z=(x-mu)/sd
    if z.shape[1]>64:
        torch.manual_seed(20261219)
        _,_,v=torch.pca_lowrank(torch.from_numpy(z),q=min(64,*z.shape),center=False,niter=3)
        proj=v.numpy()
    else:proj=np.eye(z.shape[1],dtype=np.float32)
    z=z@proj;z=np.column_stack([z,np.ones(len(z),np.float32)])
    weights=[]
    for t in range(y.shape[1]):
        yy=y[:,t];p=max(float(yy.mean()),1e-5)
        w=np.where(yy>0,0.5/p,0.5/max(1-p,1e-5))
        weights.append(np.linalg.solve(z.T@(z*w[:,None])+np.eye(z.shape[1])*.01,z.T@(w*(2*yy-1))))
    return mu,sd,proj,np.stack(weights,axis=1)
def score(probe,x,y):
    mu,sd,proj,w=probe
    z=((x-mu)/sd)@proj; pred=np.column_stack([z,np.ones(len(z))])@w
    out={}
    for t,name in enumerate(('beat','downbeat')):
        yy=y[:,t]>0;pp=pred[:,t];order=np.argsort(-pp,kind='stable'); ys=yy[order]
        ap=float((np.cumsum(ys)/np.arange(1,len(ys)+1))[ys].mean()) if ys.any() else None
        hits=pp>0;tp=int((hits&yy).sum());fp=int((hits&~yy).sum());fn=int((~hits&yy).sum())
        out[name]={'average_precision':ap,'frame_f1':2*tp/max(1,2*tp+fp+fn),'n':len(yy)}
    return out
def combine(items):
    return {k:np.concatenate([x[k] for x,_ in items]) for k in items[0][0]},np.concatenate([y for _,y in items])
def behavioral_controls(model,a,b,cfg,labels,dev):
    from gradients import trackrow,clear_rope
    from summarize import event_score,answer_score
    chosen=[min(dev,key=lambda r:float(r['duration_s'])),max(dev,key=lambda r:float(r['duration_s']))]
    with torch.inference_mode(),(OUT/'representation_behavior.jsonl').open('w') as out:
        for label in labels:
            restore(a,label)
            for i,r in enumerate(chosen):
                original=load_feature_cache(r['feature_cache'],device='cuda:0')
                donor=load_feature_cache(chosen[1-i]['feature_cache'],device='cuda:0')
                for mode in ('original','shuffle','donor','time_only','zero_transformer','zero_grid','zero_subgrid'):
                    feat=original if mode=='original' else alter(original,mode,donor)
                    for rr in (trackrow(r,'joint_list'),r):
                        clear_rope(b)
                        fl,ft,al,at=model.adapter_inputs(feat)
                        musical=interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)
                        ids=b.chat_ids([{'role':'user','content':rr['question']}],enable_thinking=False,add_generation_prompt=True)
                        inp=compose_question_embeddings(musical,ids,b.embedding_layer)
                        limit=(1200 if float(r['duration_s'])>=20 else 512) if rr['task']=='joint_list' else 64
                        g=generate(b,inp,attention_mask=torch.ones(inp.shape[:2],device=inp.device,dtype=torch.long),max_new_tokens=limit)
                        p={k:g[k] for k in ('text','eos','truncated')};p['mode']='direct'
                        m,_=event_score(rr,p) if rr['task']=='joint_list' else answer_score(rr,p)
                        out.write(json.dumps({'label':label,'mode':mode,'recording_id':r['recording_id'],
                          'duration_s':r['duration_s'],'task':rr['task'],'prediction':p,'metrics':m})+'\n')
                        out.flush()
            print('behavioral controls',label,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--labels',nargs='+');args=p.parse_args()
    if args.labels is None:args.labels=json.loads((OUT/'full_selection.json').read_text())['labels']
    torch.set_num_threads(2);bundle=json.loads((OUT/'bundles.json').read_text())
    train=bundle['update'];dev=bundle['evaluation']
    model,a,b,cfg=setup();fixed={};dest=OUT/'representation_results.jsonl'
    with torch.inference_mode(),dest.open('w') as f:
        for label in args.labels:
            restore(a,label)
            def get(r,mode='original',donor=None):
                feat=load_feature_cache(r['feature_cache'],device='cuda:0')
                if mode!='original':
                    other=load_feature_cache(donor['feature_cache'],device='cuda:0') if donor else None
                    feat=alter(feat,mode,other)
                return extract(model,a,b,cfg,feat,r)
            tr,ty=combine([get(r) for r in train])
            probes={k:fit(x,ty) for k,x in tr.items()}
            if label=='O2':fixed=probes
            for mode in ('original','shuffle','donor','time_only','zero_transformer','zero_grid','zero_subgrid'):
                items=[get(r,mode,dev[(i+1)%len(dev)] if mode=='donor' else None) for i,r in enumerate(dev)]
                dv,dy=combine(items)
                for k,x in dv.items():
                    rec={'label':label,'mode':mode,'representation':k,'geometry':geometry(x),
                         'matched_probe':score(probes[k],x,dy),'fixed_o2_probe':score(fixed[k],x,dy),
                         'train_recordings':len(train),'dev_recordings':len(dev)}
                    f.write(json.dumps(rec)+'\n')
                f.flush();print('representation',label,mode,flush=True)
    behavioral_controls(model,a,b,cfg,args.labels,dev)
if __name__=='__main__':main()
