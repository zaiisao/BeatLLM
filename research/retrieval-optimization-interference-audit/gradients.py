"""Matched, frozen-backbone gradient measurements and non-accumulating interventions."""
import argparse, copy, json, math, random
from collections import defaultdict
import numpy as np
from common import *
from bundles import read
from scripts.build_sis_manifests import fmt_one,fmt_list
from beatllm.tasks import question_for

TASKS=('beat_list','downbeat_list','joint_list','direct','intermediate','answer','combined')
STRUCT_MODE='structured_C'
COMPONENTS=('transformer','grid','subgrid','context','output','other')
def component(name):
    if name.startswith(('transformer_proj','transformer_layer_norms')):return 'transformer'
    if name.startswith('grid_proj'):return 'grid'
    if name.startswith('subgrid_proj'):return 'subgrid'
    if name.startswith('context'):return 'context'
    if name.startswith('output'):return 'output'
    return 'other'
def clear_rope(b):
    for m in b.model.modules():
        if 'rope_deltas' in m.__dict__:m.__dict__['rope_deltas']=None
def targets(r):
    beat=r['task'] in ('first_after','last_before'); ev=r['beats'] if beat else r['downbeats']
    ref=float(r['reference_time_s']); prev=max((f for f in ev if f/50<ref-1e-6),default=None)
    nxt=min((f for f in ev if f/50>ref+1e-6),default=None)
    kind='BEAT' if beat else 'DOWNBEAT'
    if STRUCT_MODE=='structured_B':
        if r['task']=='nearest_downbeat':
            inter=f'DOWNBEATS: {fmt_list(ev)}\nPREVIOUS_DOWNBEAT: {fmt_one(prev)}\nNEXT_DOWNBEAT: {fmt_one(nxt)}\n'
        else:
            after=r['task'] in ('first_after','next_downbeat')
            filt=[f for f in ev if (f/50>ref+1e-6 if after else f/50<ref-1e-6)]
            inter=f'{"BEATS" if beat else "DOWNBEATS"}: {fmt_list(ev)}\n{"AFTER_REFERENCE" if after else "BEFORE_REFERENCE"}: {fmt_list(filt)}\n'
    else:inter=f'PREVIOUS_{kind}: {fmt_one(prev)}\nNEXT_{kind}: {fmt_one(nxt)}\n'
    return inter,'ANSWER: '+r['target_response']
def trackrow(r,task):
    if task=='beat_list':ans=fmt_list(r['beats'])
    elif task=='downbeat_list':ans=fmt_list(r['downbeats'])
    else:
        db=set(r['downbeats'])
        ans='\n'.join(f'{f/50:.2f}: {"DB" if f in db else "B"}' for f in r['beats']) or 'NONE'
    return {**r,'task':task,'question':question_for(task),'target_response':ans}
def losses(model,b,cfg,r,kind):
    if kind in TASKS[:3]:
        rr=trackrow(r,kind); mode='direct'; inter=''; ans=rr['target_response']
    elif kind=='direct':
        rr=r;mode='direct';inter='';ans=r['target_response']
    else:
        rr=r;mode=STRUCT_MODE;inter,ans=targets(r)
    clear_rope(b)
    inp=prompt(model,b,cfg,rr,mode)
    tok=b.tokenizer
    ii=tok(inter,add_special_tokens=False)['input_ids'] if inter else []
    aa=tok(ans,add_special_tokens=False)['input_ids']+[b.eos_token_id]
    ids=torch.tensor([ii+aa],device=inp.device,dtype=torch.long)
    full=torch.cat((inp,b.embedding_layer(ids)),dim=1)
    positions=torch.arange(inp.shape[1]-1,inp.shape[1]-1+ids.shape[1],device=inp.device)
    out=b.model(inputs_embeds=full,attention_mask=torch.ones(full.shape[:2],device=inp.device,dtype=torch.long),
                return_dict=True,logits_to_keep=positions,use_cache=False)
    per=torch.nn.functional.cross_entropy(out.logits.float().reshape(-1,out.logits.shape[-1]),ids.reshape(-1),reduction='none')
    return (per[:len(ii)].mean(),per[len(ii):].mean()) if ii else (per.mean(),)
def grad_tuple(loss,params,retain=False):
    g=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
    return [torch.zeros_like(p,device='cpu') if v is None else v.detach().float().cpu() for p,v in zip(params,g)]
def gradients(model,a,b,cfg,r):
    params=list(a.parameters()); gs={}; ls={}
    for task in TASKS[:4]:
        l=losses(model,b,cfg,r,task)[0];ls[task]=float(l.detach());gs[task]=grad_tuple(l,params)
    li,la=losses(model,b,cfg,r,'combined')
    ls.update(intermediate=float(li.detach()),answer=float(la.detach()),combined=float((li+la).detach()/2))
    gi=grad_tuple(li,params,True);ga=grad_tuple(la,params)
    gs.update(intermediate=gi,answer=ga,combined=[(x+y)*.5 for x,y in zip(gi,ga)])
    return gs,ls
def dot(x,y,indices):
    return sum(float(torch.dot(x[i].reshape(-1),y[i].reshape(-1))) for i in indices)
def matrix(gs,names):
    groups={'all':list(range(len(names)))}
    groups.update({c:[i for i,n in enumerate(names) if component(n)==c] for c in COMPONENTS})
    allnorm={k:math.sqrt(max(0,dot(g,g,groups['all']))) for k,g in gs.items()}
    out={}
    for c,idx in groups.items():
        norms={k:math.sqrt(max(0,dot(g,g,idx))) for k,g in gs.items()}
        pairs={}
        for i,x in enumerate(TASKS):
            for y in TASKS[i+1:]:
                d=dot(gs[x],gs[y],idx); den=norms[x]*norms[y]
                pairs[x+'|'+y]={'dot':d,'cosine':d/den if den else None}
        out[c]={'norms':norms,'clipped_norms':{k:v*min(1.,1./max(allnorm[k],1e-30)) for k,v in norms.items()},'pairs':pairs,
                'negative_fraction':sum(v['cosine'] is not None and v['cosine']<0 for v in pairs.values())/max(1,sum(v['cosine'] is not None for v in pairs.values()))}
    return out
def train_mode(b):
    b.model.config.use_cache=False
    b.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    b.model.train()
    for m in b.model.modules():
        if isinstance(m,torch.nn.modules.dropout._DropoutNd):m.eval()
def eval_mode(b):
    b.model.eval();b.model.config.use_cache=True;clear_rope(b)
def avg(gs):
    return {k:[sum((g[k][i] for g in gs))/len(gs) for i in range(len(gs[0][k]))] for k in TASKS}
def state_hash(a):
    import hashlib
    h=hashlib.sha256()
    for v in a.state_dict().values():h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def loss_panel(model,b,cfg,rows):
    out=[]
    with torch.no_grad():
        for r in rows:
            d={}
            for t in ('beat_list','downbeat_list','joint_list','direct','combined'):
                v=losses(model,b,cfg,r,t)
                if t=='combined':d.update(intermediate=float(v[0]),answer=float(v[1]))
                else:d[t]=float(v[0])
            out.append(d)
    return out
def main():
    global STRUCT_MODE
    p=argparse.ArgumentParser()
    p.add_argument('--labels',nargs='+',default=['O2','A:50','A:250','B:50','B:250','C:50','C:250'])
    p.add_argument('--interventions',nargs='+',default=['O2','B:250','C:250'])
    args=p.parse_args();torch.set_num_threads(2);torch.manual_seed(7);random.seed(7)
    bundle=json.loads((OUT/'bundles.json').read_text())
    train=[bundle['update'][i] for i in (0,3,4,7)]; dev=bundle['evaluation']
    model,a,b,cfg=setup(); names=[n for n,_ in a.named_parameters()]
    dest=OUT/'gradient_alignment.jsonl'; interventions=OUT/'temporary_updates.jsonl'
    for label in args.labels:
        STRUCT_MODE='structured_B' if label.startswith('B:') else 'structured_C'
        restore(a,label); before=state_hash(a);train_mode(b); allgs=[]
        for r in train:
            gs,ls=gradients(model,a,b,cfg,r);allgs.append(gs)
            rec={'label':label,'recording_id':r['recording_id'],'duration_s':r['duration_s'],'losses':ls,'components':matrix(gs,names)}
            with dest.open('a') as f:f.write(json.dumps(rec)+'\n')
            print('gradient',label,r['duration_s'],flush=True)
        mean=avg(allgs)
        if label in args.interventions:
            base={k:v.detach().clone() for k,v in a.state_dict().items()}
            rng=torch.get_rng_state();crng=torch.cuda.get_rng_state_all();prng=random.getstate()
            eval_mode(b)
            baseline=loss_panel(model,b,cfg,dev)
            with interventions.open('a') as f:f.write(json.dumps({'label':label,'direction':'none','losses':baseline,'restored':True})+'\n')
            for task in ('joint_list','direct','intermediate','answer','combined'):
                for direction in ('sgd','sgd_clipped','adamw','adamw_unclipped'):
                    a.load_state_dict(base); clear_rope(b)
                    opt=torch.optim.AdamW(a.parameters(),lr=2e-5,weight_decay=.01)
                    # Fresh identical zero-moment optimizer for every intervention.
                    params=list(a.parameters())
                    for param,g in zip(params,mean[task]):param.grad=g.to(param.device,param.dtype).clone()
                    norm=float(torch.nn.utils.clip_grad_norm_(params,1.)) if direction in ('sgd_clipped','adamw') else math.sqrt(sum(float(g.square().sum()) for g in mean[task]))
                    if direction.startswith('sgd'):
                        with torch.no_grad():
                            for param in params:param.add_(param.grad,alpha=-2e-5)
                    else:opt.step()
                    opt.zero_grad(set_to_none=True)
                    vals=loss_panel(model,b,cfg,dev)
                    a.load_state_dict(base);torch.set_rng_state(rng);torch.cuda.set_rng_state_all(crng);random.setstate(prng);clear_rope(b)
                    restored=state_hash(a)==before
                    if not restored:raise RuntimeError('Restoration failed')
                    with interventions.open('a') as f:f.write(json.dumps({'label':label,'task':task,'direction':direction,'lr':2e-5,'weight_decay':.01 if direction.startswith('adam') else 0.,'preclip_norm':norm,'losses':vals,'restored':restored})+'\n')
                    print('intervention',label,task,direction,flush=True)
            train_mode(b)
        if state_hash(a)!=before:raise RuntimeError('Checkpoint changed')
if __name__=='__main__':main()
