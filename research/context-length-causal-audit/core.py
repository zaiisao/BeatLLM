"""Frozen projections, exact layouts and explicit Qwen position controls."""
import sys,os,json,hashlib,collections,time,dataclasses
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from windows import sliced
from segments import with_music
from beatllm.representations.temporal import timestamp_token_ids,_stable_temporal_concat
from causal_freeze import D,OLD,sha,read,write
CACHE=Path(os.environ.get('CONTEXT_AUDIT_CACHE','/tmp/beatllm-context-projections'))
PRO=D/'protocol.json'
def config():return sha(PRO)
def digest_tensor(t):
 t=t.detach().contiguous().cpu()
 return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()
def tensor_info(t):return dict(shape=list(t.shape),dtype=str(t.dtype),sha256=digest_tensor(t))
def pack(proj):
 fl,ft,al,at=proj
 return tuple(x.detach().to('cpu',dtype=torch.bfloat16 if i in (0,2) else x.dtype).contiguous() for i,x in enumerate((fl,ft,al,at)))
def blocked(model,f,local_times):
 a=model.adapter
 names=('transformer','grid','subgrid');xs=[];ts=[];blocks=[];n=round(f.duration_s*50)
 for i,name in enumerate(names):
  s=f.streams[name];mask=s.valid[0] if s.valid is not None else torch.ones(s.values.shape[1],device=s.values.device,dtype=torch.bool)
  x=s.values[:,mask].float();t=(s.times_s if s.times_s.ndim==2 else s.times_s[None])[:,mask].float()
  if i==0:x=torch.cat([m(z) for m,z in zip(a.transformer_layer_norms,x.split(a.transformer_layer_dim,-1))],-1)
  x=(a.transformer_proj,a.grid_proj,a.subgrid_proj)[i](x)+a.stream_embedding.weight[i]
  block=torch.clamp(torch.floor(t*50/250+1e-5).long(),0,5)
  u=t-block*5 if local_times else t
  freq=torch.exp(torch.linspace(0,-8,16,device=x.device,dtype=x.dtype))
  phase=u.to(x.dtype).unsqueeze(-1)*freq*(2*torch.pi)
  x=x+a.time_projection(torch.cat((phase.sin(),phase.cos()),-1))
  xs.append(x);ts.append(t);blocks.append(block)
 x=torch.cat(xs,1);t=torch.cat(ts,1);b=torch.cat(blocks,1)
 mask=b[0,:,None]!=b[0,None,:]
 z=a.output(a.context(x,mask=mask))[0];nf=xs[0].shape[1]
 return z[:nf],t[0,:nf],z[nf:],t[0,nf:]
def cutproj(p,start,end):
 fl,ft,al,at=p
 fm=(ft>=start-1e-6)&(ft<end-1e-6);am=(at>=start-1e-6)&(at<end-1e-6)
 return fl[fm],(ft[fm]-start).clamp_min(0),al[am],(at[am]-start).clamp_min(0)
def cache_path(r):return CACHE/(hashlib.sha256(r['id'].encode()).hexdigest()+'.pt')
def loadproj(r):
 p=cache_path(r)
 z=torch.load(p,map_location='cpu',weights_only=True)
 assert z['protocol']==config() and z['source']==r['cache_sha256']
 return z
def build(model,rows):
 CACHE.mkdir(parents=True,exist_ok=True)
 smoke=set(json.loads(PRO.read_text())['smoke'])
 for r in rows:
  path=cache_path(r)
  if path.exists():loadproj(r);continue
  assert sha(r['cache'])==r['cache_sha256']
  f=load_feature_cache(r['cache'],device='cuda:0')
  local=[pack(model.adapter_inputs(sliced(f,5*j,5*j+5))) for j in range(6)]
  globalp=model.adapter_inputs(f)
  glob=[pack(cutproj(globalp,5*j,5*j+5)) for j in range(6)]
  extra={}
  if r['id'] in smoke:
   for key,lt in [('D2',True),('D3',False)]:
    p=blocked(model,f,lt)
    extra[key]=[pack(cutproj(p,5*j,5*j+5)) for j in range(6)]
   surround=[]
   for j in range(6):
    lo=max(0,5*j-1);hi=min(30,5*j+6)
    p=model.adapter_inputs(sliced(f,lo,hi))
    surround.append(pack(cutproj(p,5*j-lo,5*j+5-lo)))
   extra['D4']=surround
  norms=[float(torch.cat((p[0].float().norm(dim=-1),p[2].float().norm(dim=-1))).mean()) for p in local]
  z=dict(protocol=config(),source=r['cache_sha256'],local=local,globalp=glob,extra=extra,norms=norms)
  tmp=path.with_suffix('.tmp');torch.save(z,tmp);tmp.replace(path)
  print('project',r['id'],flush=True)
class Layout:
 def __init__(self,b,cfg):
  self.b=b;self.cfg=cfg;self.dev=b.embedding_layer.weight.device
  self.dtype=b.embedding_layer.weight.dtype
  groups=[timestamp_token_ids(b.tokenizer,i,cfg) for i in range(1500)]
  self.lens=[len(x) for x in groups]
  self.anchors=[];self.anchorids=[]
  for j in range(6):
   ids=[v for g in groups[j*250:(j+1)*250] for v in g]
   self.anchorids.append(ids)
   self.anchors.append(b.embedding_layer(torch.tensor(ids,device=self.dev)).detach())
 def block(self,p,slot):
  fl,ft,al,at=[x.to(self.dev) for x in p]
  anc=self.anchors[slot];ac=torch.arange(250,device=self.dev).repeat_interleave(torch.tensor(self.lens[slot*250:(slot+1)*250],device=self.dev))
  times=torch.cat((ac.double()/50,torch.arange(250,device=self.dev).double()/50+slot*5,at.double()+slot*5))
  x=torch.cat((anc,fl.to(self.dtype),al.to(self.dtype)),0)
  order=torch.argsort(times,stable=True)
  # Anchor indices are protected in neutral/shuffle controls.
  kind=torch.cat((torch.zeros(len(anc),device=self.dev,dtype=torch.long),
       torch.ones(len(fl)+len(al),device=self.dev,dtype=torch.long)))[order]
  return x[order][None],kind
 def localblock(self,p):
  return self.block(p,0)[0]
 def question(self,text):
  ids=self.b.chat_ids([dict(role='user',content=text)],enable_thinking=False,add_generation_prompt=True)
  return self.b.embedding_layer(ids.to(self.dev)).reshape(1,-1,self.b.embedding_layer.weight.shape[-1]),ids
 def combine(self,blocks,q):
  return torch.cat([x for x,k in blocks]+[q],1)
def question(lo,hi,task='joint_list'):
 kind={'joint_list':'all beats and downbeats, labeling ordinary beats B and downbeats DB',
 'beat_list':'all beats','downbeat_list':'all downbeats'}[task]
 return f'List {kind} between {lo:.2f} and {hi:.2f} seconds in ascending order, using seconds relative to the excerpt start. Return only the timestamp list'+(' with B or DB labels' if task=='joint_list' else '')+', or NONE.'
def positions(mask,rope=None):
 bs,n=mask.shape
 phys=torch.arange(n,device=mask.device)[None].expand(bs,-1)
 if rope is None:rope=phys
 else:rope=rope.expand(bs,-1)
 return torch.stack([phys,rope,rope,rope])
def forward(b,emb,mask,pos,cache=None,use_cache=False):
 clear_rotary_state(b)
 o=b.model.model(inputs_embeds=emb,attention_mask=mask,position_ids=pos,
   past_key_values=cache,use_cache=use_cache,return_dict=True)
 return o.last_hidden_state,o.past_key_values
def token_parts(tok,ids):
 text=tok.decode(ids,skip_special_tokens=False)
 enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
 if enc['input_ids']!=ids:return ['unknown']*len(ids)
 import re
 kinds=[]
 for a,c in enc['offset_mapping']:
  s=text[a:c]
  kinds.append('timestamp' if any(v.isdigit() for v in s) else 'type' if 'B' in s else 'format')
 return kinds
def reference_text(events):
 return ''.join(f'{t:.2f}: {k}\n' for t,k in events) if events else 'NONE'
def teacher(b,emb,mask,pos,events,hidden=False):
 ids=b.tokenizer(reference_text(events),add_special_tokens=False)['input_ids']
 ids=ids+[b.eos_token_id]
 dev=emb.device;ids_t=torch.tensor([ids],device=dev)
 extra=b.embedding_layer(ids_t[:,:-1])
 # Caller can provide batch 2 for the recurrent mask contract.
 bs=emb.shape[0];extra=extra.expand(bs,-1,-1)
 ext=torch.cat((emb,extra),1);n=len(ids)-1
 m=torch.cat((mask,torch.ones((bs,n),device=dev,dtype=mask.dtype)),1)
 p=pos[:,:,:]
 ep=p[:,:,-1:]+torch.arange(1,n+1,device=dev)[None,None,:]
 p=torch.cat((p,ep),2)
 h,_=forward(b,ext,m,p)
 logits=b.model.lm_head(h[0,emb.shape[1]-1:])
 lp=torch.log_softmax(logits.float(),-1).gather(-1,ids_t[0,:,None]).squeeze(-1)
 kinds=token_parts(b.tokenizer,ids[:-1])+['eos']
 return dict(ids=ids,kinds=kinds,logp=lp.cpu().tolist(),first=float(lp[0])),h[0,emb.shape[1]-1].float().cpu() if hidden else None
def generate_exp(b,emb,mask,pos,limit,prefix=None):
 dev=emb.device;bs=emb.shape[0];prefix=prefix or []
 if prefix:
  ids=torch.tensor(prefix,device=dev)[None].expand(bs,-1)
  emb=torch.cat((emb,b.embedding_layer(ids)),1)
  mask=torch.cat((mask,torch.ones((bs,len(prefix)),device=dev,dtype=mask.dtype)),1) if False else mask
 # Prefix handled below, separately from the initial prefill.
 raise RuntimeError('use generate_cached')
def generate_cached(b,emb,mask,pos,limit,prefix=()):
 dev=emb.device;bs=emb.shape[0]
 if prefix:
  n=len(prefix);ids=torch.tensor(prefix,device=dev)[None].expand(bs,-1)
  emb=torch.cat((emb,b.embedding_layer(ids)),1)
  mask=torch.cat((mask,torch.ones((bs,n),device=dev,dtype=mask.dtype)),1)
  pos=torch.cat((pos,pos[:,:,-1:]+torch.arange(1,n+1,device=dev)[None,None,:]),2)
 h,cache=forward(b,emb,mask,pos,use_cache=True)
 out=[];done=False
 for i in range(limit):
  token=b.model.lm_head(h[0,-1]).float().argmax(-1)
  v=int(token);out.append(v)
  if v==b.eos_token_id:done=True;break
  if i+1==limit:break
  ids=token.reshape(1,1).expand(bs,-1)
  mask=torch.cat((mask,torch.ones((bs,1),device=dev,dtype=mask.dtype)),1)
  pos=pos[:,:,-1:]+1
  h,cache=forward(b,b.embedding_layer(ids),mask,pos,cache,True)
 return dict(ids=out,text=b.tokenizer.decode(out,skip_special_tokens=True).strip(),eos=done,truncated=not done)
def make_batch(x,rope=None,mask=None,bs=1):
 x=x.expand(bs,-1,-1).contiguous()
 if mask is None:mask=torch.ones(x.shape[:2],device=x.device,dtype=torch.long)
 else:mask=mask.expand(bs,-1).contiguous()
 return x,mask,positions(mask,rope)
def norm_hidden(h):return None if h is None else tensor_info(h)
