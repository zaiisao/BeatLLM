"""Frozen inference. Persist raw predictions before any metric calculation."""
from core import *
from common import setup,restore
from functools import lru_cache
import argparse, re, math
PANEL=json.loads(PRO.read_text())['panel']
BY={r['id']:r for r in PANEL}
SMOKE=json.loads(PRO.read_text())['smoke']
DON=json.loads((D/'donors.json').read_text())['blocks']
QUEST={k:v['question'] for k,v in read(OLD/'manifest.jsonl')[0]['rows'].items()}
GOLD={r['id']:[(float(t),'DB' if db else 'B') for t,db in r['events']] for r in read(OLD/'references.jsonl')}
@lru_cache(maxsize=8)
def proj(rid):return loadproj(BY[rid])
def target(rid,j,local=False):
 return [(t-5*j if local else t,k) for t,k in GOLD[rid] if 5*j-1e-9<=t<5*j+5-1e-9]
def local_events(rid,j):return target(rid,j,True)
def tensor_hashes(blocks):return [digest_tensor(x) for x,_ in blocks]
def addq(l,blocks,qtext):
 q,ids=l.question(qtext)
 return l.combine(blocks,q),ids
def bblocks(l,rid,j,cond):
 z=proj(rid);base=[l.block(p,k) for k,p in enumerate(z['local'])]
 if cond=='B6':return [base[j]],0
 blocks=[]
 for k,(x,kind) in enumerate(base):
  if k==j or cond in ('B0','B1','B2','B4'):pass
  elif cond=='B3':
   d=DON[rid+'|'+str(k)]
   if d is None:raise ValueError('no exact-count donor')
   p=proj(d['id'])['local'][d['block']]
   assert len(p[2])==len(z['local'][k][2])
   x,kind=l.block(p,k)
  elif cond=='B5':
   # Repeated target content on the destination's timestamp and auxiliary slots.
   src=z['local'][j];dst=z['local'][k]
   ix=torch.linspace(0,max(0,len(src[2])-1),len(dst[2])).round().long()
   if len(src[2])==0 and len(dst[2])>0:raise ValueError('empty repeated auxiliary')
   p=(src[0],dst[1],src[2][ix],dst[3]);x,kind=l.block(p,k)
  else:raise ValueError(cond)
  if k!=j and cond=='B1':
   x=x.clone();x[:,kind==1]=0
  if k!=j and cond=='B2':
   x=x.clone();idx=torch.where(kind==1)[0]
   g=torch.Generator(device='cpu').manual_seed(int(hashlib.sha256((rid+str(k)).encode()).hexdigest()[:8],16))
   perm=torch.randperm(len(idx),generator=g).to(idx.device);x[:,idx]=x[:,idx[perm]]
  blocks.append((x,kind))
 return blocks,j
def binput(l,rid,j,cond,task):
 blocks,at=bblocks(l,rid,j,cond)
 q,ids=l.question(question(5*j,5*j+5,task))
 x=l.combine(blocks,q)
 n0=sum(v.shape[1] for v,k in blocks[:at]);n1=n0+blocks[at][0].shape[1]
 mask=torch.ones((1,x.shape[1]),device=x.device,dtype=torch.long)
 if cond=='B0':
  mask[:,:n0]=0;mask[:,n1:sum(v.shape[1] for v,k in blocks)]=0
  x,mask,pos=make_batch(x,mask=mask,bs=2)
 else:pos=positions(mask)
 return x,mask,pos,n1-1,dict(target_sha=digest_tensor(blocks[at][0]),question_sha=digest_tensor(ids),
  target_span=[n0,n1],music_tokens=sum(v.shape[1] for v,k in blocks),mask_tokens=int((mask[0]==0).sum()))
def dinput(l,rid,j,cond,task):
 z=proj(rid)
 key={'D0':'local','D1':'globalp','D2':'D2','D3':'D3','D4':'D4'}[cond]
 p=z[key][j] if key in ('local','globalp') else z['extra'][key][j]
 m,kind=l.block(p,0)
 q,ids=l.question(QUEST[task])
 x=torch.cat((m,q),1);mask=torch.ones(x.shape[:2],device=x.device,dtype=torch.long)
 return x,mask,positions(mask),m.shape[1]-1,dict(target_sha=digest_tensor(m),question_sha=digest_tensor(ids),
  target_span=[0,m.shape[1]],music_tokens=m.shape[1],mask_tokens=0)
def ainput(l,rid,cond,d):
 x,mask,pos,end,meta=dinput(l,rid,0,'D0','joint_list')
 n=x.shape[1];musicn=end+1
 z=proj(rid)
 extra=sum(l.block(z['local'][k],k)[0].shape[1] for k in range(1,d//5))
 if cond=='A0':extra=0
 if cond=='A1':
  pos[1:]+=extra
 elif cond in ('A2','A3'):
  pad=x.new_zeros((1,extra,x.shape[-1]));x=torch.cat((pad,x),1)
  mask=torch.cat((mask.new_zeros((1,extra)),mask),1)
  rope=torch.cat((mask.new_zeros((1,extra)),torch.arange(n,device=x.device)[None]+(extra if cond=='A3' else 0)),1)
  x,mask,pos=make_batch(x,rope=rope,mask=mask,bs=2);end+=extra
 elif cond=='A4':
  pos[1:,:,musicn:]+=extra
 elif cond!='A0':raise ValueError(cond)
 if cond not in ('A2','A3'):x,mask,pos=make_batch(x,rope=pos[1],mask=mask,bs=2)
 meta.update(offset=extra,mask_tokens=int((mask[0]==0).sum()),physical_tokens=x.shape[1])
 return x,mask,pos,end,meta
def append_prefix(b,x,mask,pos,ids):
 if not ids:return x,mask,pos
 bs=x.shape[0];t=torch.tensor(ids,device=x.device)[None].expand(bs,-1)
 x=torch.cat((x,b.embedding_layer(t)),1);mask=torch.cat((mask,mask.new_ones((bs,len(ids)))),1)
 pos=torch.cat((pos,pos[:,:,-1:]+torch.arange(1,len(ids)+1,device=x.device)[None,None]),2)
 return x,mask,pos
def measure(b,x,mask,pos,end,events,task,baseline=None,prefix=(),gen=True):
 if task=='joint_list':text=reference_text(events)
 else:text=', '.join(f'{t:.2f}' for t,k in events if task=='beat_list' or k=='DB') or 'NONE'
 ids=b.tokenizer(text,add_special_tokens=False)['input_ids'];ids=ids+[b.eos_token_id]
 start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 xx,mm,pp=append_prefix(b,x,mask,pos,list(prefix))
 L=xx.shape[1];ex,em,ep=append_prefix(b,xx,mm,pp,ids[:-1])
 captures={};handles=[]
 layers=b.model.model.language_model.layers
 def hook(key):
  def fn(mod,args,out):
   v=out[0] if isinstance(out,tuple) else out
   captures[key]=v[0,[end,L-1]].float().detach().cpu()
  return fn
 for j in (0,7,15,23,31):handles.append(layers[j].register_forward_hook(hook(str(j))))
 try:h,_=forward(b,ex,em,ep)
 finally:
  for handle in handles:handle.remove()
 logits=b.model.lm_head(h[0,L-1:L-1+len(ids)]).float()
 it=torch.tensor(ids,device=x.device)
 lp=logits.gather(-1,it[:,None]).squeeze(-1)-torch.logsumexp(logits,-1)
 del h,logits
 kinds=token_parts(b.tokenizer,ids[:-1])+['eos']
 dif={}
 if baseline is not None:
  for k,v in captures.items():
   w=baseline[k];d=v-w
   dif[k]=dict(mae=d.abs().mean(-1).tolist(),max=d.abs().amax(-1).tolist(),
    cosine=torch.nn.functional.cosine_similarity(v,w,dim=-1).tolist())
 torch.cuda.synchronize()
 out=dict(reference_ids=ids,token_kinds=kinds,logp=lp.cpu().tolist(),
  hidden_hash={k:digest_tensor(v) for k,v in captures.items()},hidden_difference=dif)
 if gen:out['generation']=generate_cached(b,xx,mm,pp,512)
 torch.cuda.synchronize()
 out.update(wall_s=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
  input_tokens=xx.shape[1],prefix_tokens=len(prefix))
 return out,captures
def append(path,row):
 with path.open('a') as f:
  f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def run(stage):
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 path=D/(stage+'_raw.jsonl')
 source=hashlib.sha256((config()+sha(D/'donors.json')+sha(Path(__file__))+sha(Path(__file__).with_name('core.py'))).encode()).hexdigest()
 old=read(path) if path.exists() else []
 assert all(r['config']==source for r in old),'stale run'
 done={r['key'] for r in old};assert len(done)==len(old)
 with torch.inference_mode():
  if stage=='primary':
   jobs=[(r['id'],0,c,'joint_list') for r in PANEL for c in ('B6','B4','B3','D0','D1')]
  elif stage=='standalone':
   jobs=[(r['id'],0,c,t) for r in PANEL for t in ('beat_list','downbeat_list') for c in ('B6','B4','B3','D0','D1')]
  elif stage=='extended':
   jobs=[(rid,j,c,'joint_list') for rid in SMOKE for j in (0,2,5) for c in
      ('B6','B4','B3','B0','B1','B2','B5','D0','D1','D2','D3','D4') if j!=0 or c not in ('B6','B4','B3','D0','D1')]
  elif stage=='position':
   jobs=[(rid,d,c,'joint_list') for rid in SMOKE for d in (10,20,30) for c in ('A0','A1','A2','A3','A4') if c!='A0' or d==10]
  else:raise ValueError(stage)
  baselines={};last=None
  for rid,j,c,task in jobs:
   key=f'{rid}|{j}|{c}|{task}'
   group=(rid,j,task)
   if group!=last:baselines={};last=group
   if stage=='position':
    x,mask,pos,end,meta=ainput(l,rid,c,j);ev=local_events(rid,0);basekey=(rid,'A')
   elif c.startswith('B'):
    x,mask,pos,end,meta=binput(l,rid,j,c,task);ev=target(rid,j);basekey=(rid,j,task,'B')
   else:
    x,mask,pos,end,meta=dinput(l,rid,j,c,task);ev=local_events(rid,j);basekey=(rid,j,task,'D')
   baseline=baselines.get(basekey)
   # Recompute baseline hidden states on resume without generating.
   if baseline is None and ((stage=='position' and c!='A0') or
     (stage!='position' and c not in ('B6','D0'))):
    if stage=='position':bx,bm,bp,be,_=ainput(l,rid,'A0',10);bev=local_events(rid,0)
    elif c.startswith('B'):bx,bm,bp,be,_=binput(l,rid,j,'B6',task);bev=target(rid,j)
    else:bx,bm,bp,be,_=dinput(l,rid,j,'D0',task);bev=local_events(rid,j)
    _,baseline=measure(b,bx,bm,bp,be,bev,task,gen=False);baselines[basekey]=baseline
   if key in done:
    if c in ('A0','B6','D0'):
     _,baseline=measure(b,x,mask,pos,end,ev,task,gen=False);baselines[basekey]=baseline
    continue
   gen=stage!='position' or j==30 or c=='A0'
   result,hidden=measure(b,x,mask,pos,end,ev,task,baseline,gen=gen)
   if c in ('A0','B6','D0'):baselines[basekey]=hidden
   append(path,dict(key=key,config=source,id=rid,block=(0 if stage=='position' else j),
     offset_seconds=(j if stage=='position' else None),condition=c,task=task,layout=meta,**result))
   done.add(key);print(stage,len(done),'/',len(jobs),key,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['primary','standalone','extended','position']);run(p.parse_args().stage)
