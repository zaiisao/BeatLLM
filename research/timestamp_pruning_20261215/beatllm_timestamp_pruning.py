#!/usr/bin/env python3
"""Frozen Qwen timestamp embedding pruning; no audio/checkpoints/LLM updates.
Python 3.10+, torch, transformers (the project's existing Qwen3.5 environment).
Run --help. All outputs written under --out; no network by default.
"""
import argparse, collections, csv, inspect, itertools, json, math, os, random, re, statistics, time
from pathlib import Path
import torch
import torch.nn.functional as F

ROLES = ('sec_tens','sec_ones','dot','tenths','hundredths','colon')
BUDGETS = '3072,2048,1024,512,256,128,64,32'
QUESTIONS = {
 'scalar': ['Return the marked timestamp in seconds as a single decimal number with two decimal places.', 'What is the time of TARGET in seconds? Output only the number, with two decimal places.'],
 'point': ['Return the timestamp of TARGET in seconds. Output only one number with two decimal places.', 'Find TARGET and give its time in seconds, to two decimal places. Return only the number.'],
 'list': ['Return a JSON array of all BEAT timestamps in seconds, in ascending order. Do not include REST frames. Use two decimal places and no explanation.', 'List every time marked BEAT, in increasing order, as a JSON array of decimal seconds. Ignore REST. Output only the array.'],
 'compare': ['Which marked timestamp is earlier, A or B? Output only A or B.', 'Choose the earlier time: A or B. Answer with the single letter only.']}

def args():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model',default='Qwen/Qwen3.5-9B'); p.add_argument('--revision',default='c202236235762e1c871ad0ccb60c8ee5ba337b9a'); p.add_argument('--out',default='timestamp_pruning_results')
 p.add_argument('--device',default='cuda:0'); p.add_argument('--allow-download',action='store_true'); p.add_argument('--seed',type=int,default=20261215)
 p.add_argument('--budgets',default=BUDGETS); p.add_argument('--modes',default='shared,role'); p.add_argument('--steps-per-stage',type=int,default=48); p.add_argument('--warmup',type=int,default=8); p.add_argument('--batch-size',type=int,default=2); p.add_argument('--eval-batch',type=int,default=4); p.add_argument('--lr',type=float,default=.04)
 p.add_argument('--eval-per-task',type=int,default=24); p.add_argument('--random-reps',type=int,default=2); p.add_argument('--dense-per-task',type=int,default=3); p.add_argument('--dense-durations',default='5,10,20,30'); p.add_argument('--dense-top',type=int,default=2)
 p.add_argument('--max-drop',type=float,default=.02); p.add_argument('--min-baseline',type=float,default=.85); p.add_argument('--norm',choices=['match','raw'],default='match'); p.add_argument('--merge-steps',type=int,default=100); p.add_argument('--no-merge',action='store_true'); p.add_argument('--smoke',action='store_true'); p.add_argument('--data-only',action='store_true'); return p.parse_args()

def stamp(i): return f'{i//50}.{(i%50)*2:02d}'
def role_ids(i): return ([0] if i>=500 else [])+[1,2,3,4,5] if i<5000 else [0]*(len(str(i//50))-1)+[1,2,3,4,5]
def answer(task, events):
 if task=='compare': return events
 if task in ('point','scalar'): return stamp(events[0])
 return '['+', '.join(stamp(i) for i in events)+']'

def make_example(rng, task, pool, q, dense_sec=None, mini=False):
 # All addresses have 20 ms resolution. In short panels *all* supplied times
 # come from the appropriate split; in dense panels only event targets do.
 if task=='scalar':
  i=rng.choice(pool); rows=[(i,'TARGET')]; gold=[i]
 elif task=='compare':
  s=set(pool); pairs=[i for i in pool if i+1 in s]
  if not pairs: raise ValueError('no adjacent pairs in split')
  i=rng.choice(pairs); first=rng.choice([True,False]); rows=[(i,'A'),(i+1,'B')] if first else [(i+1,'A'),(i,'B')]; gold='A' if first else 'B'
 else:
  if dense_sec is not None:
   n=int(50*dense_sec); ix=list(range(n)); avail=[i for i in pool if i<n]
   # Keep BEAT count small enough for generation budgets, with realistic density.
   count=max(2,round(dense_sec*2)) if task=='list' else 1
   target=sorted(rng.sample(avail,min(count,len(avail))))
  elif mini:
   start=rng.randrange(0,1450); ix=list(range(start,start+50)); avail=sorted(set(ix)&set(pool)); target=sorted(rng.sample(avail,min(len(avail),rng.randint(2,5) if task=='list' else 1)))
   if not target: return make_example(rng,task,pool,q)
  else:
   ix=sorted(rng.sample(pool,rng.randint(6,14))); target=sorted(rng.sample(ix,rng.randint(2,5) if task=='list' else 1))
  gold=target; st=set(target); rows=[(i,('BEAT' if task=='list' else 'TARGET') if i in st else 'REST') for i in ix]
 return {'task':task,'rows':rows,'gold':gold,'answer':answer(task,gold),'q':q,'duration':dense_sec,'mini':mini}

def datasets(a):
 r=random.Random(a.seed); blocks=list(range(750)); r.shuffle(blocks); # adjacent two-frame blocks
 # Separate train, validation (selection), test (final); no scalar/sparse values overlap.
 valb=set(blocks[:150]); testb=set(blocks[150:300]); train=[i for i in range(1500) if i//2 not in valb|testb]; val=[i for i in range(1500) if i//2 in valb]; test=[i for i in range(1500) if i//2 in testb]
 def panel(pool,seed,q):
  rr=random.Random(seed); return [make_example(rr,t,pool,q) for t in QUESTIONS for _ in range(a.eval_per_task)]
 # Wording held out at test, to avoid selection on test. OOD scalar tests use different values, not longer input.
 valset=panel(val,a.seed+1,0); testset=panel(test,a.seed+2,1)
 ext=panel(list(range(1500,3000)),a.seed+3,1)
 rr=random.Random(a.seed+4); dense=[make_example(rr,t,test,1,float(d)) for d in a.dense_durations.split(',') for t in ('point','list') for _ in range(a.dense_per_task)]
 for name,p in [('val',valset),('test',testset),('extrapolation',ext),('dense',dense)]:
  for j,x in enumerate(p): x['id']=f'{name}-{j:04d}'
 return train, valset,testset,ext,dense

class Codec:
 def __init__(self,tok):
  self.tok=tok; self.cache={}; self.templates={}; self.markers={x:self.enc(' '+x+'\n') for x in ['TARGET','REST','BEAT','A','B']}
  self.pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
  if self.pad is None: self.pad=0
  for task,qs in QUESTIONS.items():
   for q,question in enumerate(qs):
    # Use the actual chat template, splice only the anchor/marker evidence.
    user='All timestamps below are absolute decimal seconds (not minutes:seconds). The colon after a timestamp is a separator.\nRecords:\nEVIDENCEPLACEHOLDER\n'+question
    if getattr(tok,'chat_template',None):
     try: txt=tok.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
     except TypeError: txt=tok.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
    else: txt=user+'\nAnswer: '
    pre,post=txt.split('EVIDENCEPLACEHOLDER'); self.templates[task,q]=(self.enc(pre),self.enc(post))
 def enc(self,s): return self.tok.encode(s,add_special_tokens=False)
 def anchor(self,i):
  if i not in self.cache:
   s=stamp(i)+':'; ids=self.enc(s); chars=list(s); roles=role_ids(i)
   if len(ids)!=len(chars) or len(roles)!=len(ids) or any(self.enc(c)!=[v] for c,v in zip(chars,ids)):
    raise RuntimeError(f'Unexpected tokenizer segmentation for {s}: {ids}. Use the audited Qwen tokenizer.')
   self.cache[i]=(ids,roles)
  return self.cache[i]
 def encode(self,x,train=False,merge=0):
  pre,post=self.templates[x['task'],x['q']]; ids=list(pre); roles=[-1]*len(ids); spans=[]
  for i,m in x['rows']:
   ti,tr=self.anchor(i)
   if merge:
    spans.append((len(ids),ti,tr)); ids.extend([self.pad]*merge); roles.extend([-1]*merge)
   else: ids.extend(ti); roles.extend(tr)
   mi=self.markers[m]; ids.extend(mi); roles.extend([-1]*len(mi))
  ids.extend(post); roles.extend([-1]*len(post)); prompt=len(ids)
  if train:
   target=self.enc(x['answer']);
   if self.tok.eos_token_id is not None: target=target+[self.tok.eos_token_id]
   ids.extend(target); roles.extend([-1]*len(target))
  return ids,roles,prompt,spans

class Runner:
 def __init__(self,a):
  from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
  self.a=a; self.device=torch.device(a.device); self.out=Path(a.out); self.out.mkdir(parents=True,exist_ok=True)
  local=Path(a.model).exists(); kw=dict(local_files_only=not a.allow_download,trust_remote_code=False)
  if not local and a.revision: kw['revision']=a.revision
  self.tok=AutoTokenizer.from_pretrained(a.model,**kw); cfg=AutoConfig.from_pretrained(a.model,**kw)
  # Qwen3.5 may be registered as a conditional generation class in this runtime.
  import transformers
  arch=(getattr(cfg,'architectures',None) or [''])[0]; cls=getattr(transformers,arch,None) if arch else None
  if cls is None: cls=AutoModelForCausalLM
  try: self.model=cls.from_pretrained(a.model,torch_dtype=torch.bfloat16,**kw).to(self.device).eval()
  except (ValueError,TypeError) as e:
   if cls is not AutoModelForCausalLM: raise
   fallback=getattr(transformers,'AutoModelForImageTextToText',None)
   if fallback is None: raise e
   self.model=fallback.from_pretrained(a.model,torch_dtype=torch.bfloat16,**kw).to(self.device).eval()
  self.model.requires_grad_(False); self.embedding=self.model.get_input_embeddings(); self.d=self.embedding.weight.shape[-1]; self.codec=Codec(self.tok)
  self.fwd=inspect.signature(self.model.forward).parameters; self.keep='logits_to_keep' if 'logits_to_keep' in self.fwd else ('num_logits_to_keep' if 'num_logits_to_keep' in self.fwd else None)
  self.gen_args={'do_sample':False,'pad_token_id':self.codec.pad,'use_cache':True}
  self.rng=random.Random(a.seed+99); self.torch_rng=torch.Generator(device=self.device).manual_seed(a.seed)
  self.raw=(self.out/'predictions.jsonl').open('a',buffering=1); self.curve=(self.out/'training.jsonl').open('a',buffering=1)
  self.metrics=[]; self.masks={}; self.eval_masks={}; self.train_times={}; self.magnitude_cache=None
  print(f'Loaded {type(self.model).__name__}, width={self.d}, frozen, device={self.device}',flush=True)
 def mask_emb(self,e,mask):
  z=e*mask.to(e.dtype)
  if self.a.norm=='match':
   # Norm control matches unmasked token energy, not the direction. Zero stays zero.
   n=e.float().norm(dim=-1,keepdim=True); nz=z.float().norm(dim=-1,keepdim=True)
   z=(z.float()*(n/nz.clamp_min(1e-8))).to(e.dtype)
  return z
 def batch(self,examples,mask=None,train=False,merge=None):
  k=0 if merge is None else merge.groups; enc=[self.codec.encode(x,train,k) for x in examples]; length=max(len(x[0]) for x in enc); b=len(enc)
  ids=torch.full((b,length),self.codec.pad,device=self.device,dtype=torch.long); roles=torch.full_like(ids,-1); att=torch.zeros_like(ids); labels=torch.full_like(ids,-100); allsp=[]
  for j,(ii,rr,p,sp) in enumerate(enc):
   # Right-pad teacher-forced training; left-pad generation for last-position logits.
   off=0 if train else length-len(ii); end=off+len(ii); ids[j,off:end]=torch.tensor(ii,device=self.device); roles[j,off:end]=torch.tensor(rr,device=self.device); att[j,off:end]=1
   if train: labels[j,off+p:end]=ids[j,off+p:end]
   for s,ti,tr in sp: allsp.append((j,off+s,ti,tr))
  emb=self.embedding(ids).detach()
  if mask is not None:
   ix=roles>=0; rid=roles[ix] if mask.shape[0]>1 else torch.zeros_like(roles[ix]); emb=emb.clone(); emb[ix]=self.mask_emb(emb[ix],mask[rid])
  if merge is not None and allsp:
   # Group by anchor length; avoids per-frame GPU kernels on dense prompts.
   emb=emb.clone()
   for l in sorted(set(len(s[2]) for s in allsp)):
    ss=[s for s in allsp if len(s[2])==l]; ti=torch.tensor([s[2] for s in ss],device=self.device); tr=torch.tensor([s[3] for s in ss],device=self.device); z=merge(self.embedding(ti).detach(),tr)
    j=torch.tensor([s[0] for s in ss],device=self.device); pos=torch.tensor([s[1] for s in ss],device=self.device)
    emb[j[:,None],pos[:,None]+torch.arange(k,device=self.device)]=z.to(emb.dtype)
  return emb,att,labels,enc
 def loss(self,examples,mask=None,merge=None):
  emb,att,labels,_=self.batch(examples,mask,True,merge); idx=(labels[:,1:]!=-100); positions=idx.any(0).nonzero().flatten()
  kwargs={'inputs_embeds':emb,'attention_mask':att,'use_cache':False,'return_dict':True}
  if self.keep: kwargs[self.keep]=positions
  # Text-only training must discard stale multimodal generation position state.
  if hasattr(self.model.model, "rope_deltas"): self.model.model.rope_deltas=None
  out=self.model(**kwargs); logits=out.logits
  if self.keep and logits.shape[1]==positions.numel():
   target=labels[:,1:][:,positions]; good=target!=-100; pred=logits[good]; target=target[good]
  else:
   pred=logits[:,:-1][idx]; target=labels[:,1:][idx]
  return F.cross_entropy(pred.float(),target)
 @torch.no_grad()
 def evaluate(self,name,panel,mask=None,merge=None,split='val',batch=None):
  start=time.time(); results=[]; batch=batch or self.a.eval_batch
  if self.device.type=='cuda': torch.cuda.reset_peak_memory_stats(self.device)
  # Stable grouping by task and prompt length; avoid enormous pad-to-longest cost.
  ordered=sorted(panel,key=lambda x:(x['task'],len(x['rows'])))
  for j in range(0,len(ordered),batch):
   ex=ordered[j:j+batch]; emb,att,_,enc=self.batch(ex,mask,False,merge)
   cap=max(12 if x['task']!='list' else 8*len(x['gold'])+12 for x in ex)
   out=self.model.generate(inputs_embeds=emb,attention_mask=att,max_new_tokens=cap,**self.gen_args)
   # HF inputs_embeds-only generation should return only newly generated ids.
   # Some versions include a dummy BOS; skip_special_tokens handles it.
   for x,y,e in zip(ex,out,enc):
    ids=y.tolist(); eos=getattr(self.model.generation_config,'eos_token_id',None); eos=set(eos if isinstance(eos,(list,tuple)) else ([eos] if eos is not None else [])); end=next((j+1 for j,v in enumerate(ids) if v in eos),None); ids=ids[:end] if end is not None else ids; txt=self.tok.decode(ids,skip_special_tokens=True).strip(); m=score(x,txt)
    row={'condition':name,'split':split,'id':x['id'],'task':x['task'],'duration':x['duration'],'gold':x['gold'],'answer':x['answer'],'prediction':txt,'input_positions':e[2],'generated_tokens':len(ids),'generation_cap':cap,'eos_seen':end is not None,'hit_cap':end is None and len(ids)>=cap,**m}
    self.raw.write(json.dumps(row)+'\n'); results.append(row)
  summary=summarize(results); summary.update(condition=name,split=split,seconds=round(time.time()-start,3),n=len(results),peak_allocated_gib=round(torch.cuda.max_memory_allocated(self.device)/2**30,3) if self.device.type=='cuda' else None); self.metrics.append(summary)
  print(name,split,' '.join(f'{k}={v:.3f}' for k,v in summary['task_primary'].items()),flush=True)
  self.save_metrics(); return summary
 def save_metrics(self):
  (self.out/'metrics.json').write_text(json.dumps(self.metrics,indent=2))
  if not self.metrics: return
  with (self.out/'metrics.csv').open('w') as f:
   w=csv.DictWriter(f,fieldnames=['condition','split','n','scalar','point','compare','list','strict_valid','mean_input_positions','seconds']); w.writeheader()
   for m in self.metrics: w.writerow({**{k:m[k] for k in ('condition','split','n','strict_valid','mean_input_positions','seconds')},**m['task_primary']})
 def train_batch(self,pool):
  return [make_example(self.rng,self.rng.choice(list(QUESTIONS)),pool,0,mini=self.rng.random()<.15) for _ in range(self.a.batch_size)]
 def optimize_mask(self,mode,pool,val,base,budgets):
  a=self.a; n=1 if mode=='shared' else len(ROLES); d=self.d
  logits=torch.nn.Parameter(torch.randn((n,d),generator=self.torch_rng,device=self.device)*.005); active=torch.ones_like(logits,dtype=torch.bool)
  opt=torch.optim.Adam([logits],lr=a.lr); order=[]
  def ste(k):
   soft=logits.sigmoid()*active; rank=logits.masked_fill(~active,-1e9); hard=torch.zeros_like(logits).scatter_(1,rank.topk(k,dim=1).indices,1.)
   return hard+soft-soft.detach()
  for step in range(a.warmup):
   opt.zero_grad(set_to_none=True); loss=self.loss(self.train_batch(pool),ste(d)); loss.backward(); opt.step()
  for k in budgets:
   start=time.time(); name=f'{mode}_k{k}'
   for step in range(a.steps_per_stage):
    opt.zero_grad(set_to_none=True); loss=self.loss(self.train_batch(pool),ste(k)); loss.backward(); opt.step()
    self.curve.write(json.dumps({'condition':name,'step':step,'loss':float(loss.detach())})+'\n')
   with torch.no_grad(): hard=(ste(k).detach()>.5).float(); active=hard.bool().clone()
   self.masks[name]=hard; self.eval_masks[name]=hard; torch.save({'mask':hard.cpu(),'scores':logits.detach().cpu(),'mode':mode,'k':k},self.out/f'{name}.pt')
   self.train_times[name]=round(time.time()-start,3); result=self.evaluate(name,val,hard); order.append((name,result,k))
   # Same active-dimensional budget and identical norm policy for both controls.
   for rep in range(a.random_reps):
    rank=torch.rand((n,d),generator=self.torch_rng,device=self.device); rm=torch.zeros_like(rank).scatter_(1,rank.topk(k,dim=1).indices,1.); rn=f'{mode}_k{k}_random{rep}'; self.eval_masks[rn]=rm; self.evaluate(rn,val,rm)
   mm=self.magnitude(n,k); mn=f'{mode}_k{k}_magnitude'; self.eval_masks[mn]=mm; self.evaluate(mn,val,mm)
  return order
 def magnitude(self,n,k):
  # RMS of actual timestamp character embeddings, per role; not just largest values of one digit.
  if self.magnitude_cache is None:
   acc=torch.zeros((len(ROLES),self.d),device=self.device); counts=torch.zeros(len(ROLES),device=self.device)
   # The actual digit vocabulary is tiny; count occurrences instead of constructing thousands of vectors.
   freq=collections.Counter((r,v) for i in range(1500) for v,r in zip(*self.codec.anchor(i)))
   for (r,v),count in freq.items():
    vec=self.embedding(torch.tensor([v],device=self.device)).detach().float()[0]; acc[r]+=count*vec.square(); counts[r]+=count
   self.magnitude_cache=acc,counts
  acc,counts=self.magnitude_cache
  if n==1: acc=acc.sum(0,keepdim=True)/counts.sum()
  else: acc=acc/counts[:,None].clamp_min(1)
  return torch.zeros_like(acc).scatter_(1,acc.topk(k,dim=1).indices,1.)

class Packed(torch.nn.Module):
 """Bounded follow-up: fixed disjoint role support within each packed group;
 train ONLY scalar per-role gates (not a new encoder or Qwen)."""
 def __init__(self,mask,scores,groups,norm):
  super().__init__(); self.groups=groups; self.norm=norm; self.d=mask.shape[-1]; self.register_buffer('role_groups',torch.tensor([0,0,0,1,1,1] if groups==2 else [0]*6,device=mask.device)); self.gain=torch.nn.Parameter(torch.zeros(6,device=mask.device));
  # Preserve each learned subset where possible. Allocate disjoint dimensions by importance.
  allocated=torch.zeros_like(mask); cap=min(int(mask[0].sum().item()),self.d//(6 if groups==1 else 3));
  for g in range(groups):
   used=torch.zeros(self.d,dtype=torch.bool,device=mask.device); rs=[r for r in range(6) if int(self.role_groups[r])==g]
   # Greedy round-robin assignment, favoring learned mask before learned score.
   rankings=[(scores[r]+mask[r]*100).argsort(descending=True).tolist() for r in rs]; ptr=[0]*len(rs)
   used_cpu=set()
   for _ in range(cap):
    for j,r in enumerate(rs):
     while rankings[j][ptr[j]] in used_cpu: ptr[j]+=1
     idx=rankings[j][ptr[j]]; used_cpu.add(idx); allocated[r,idx]=1; ptr[j]+=1
  self.register_buffer('support',allocated)
 def forward(self,e,r):
  m=self.support[r].to(e.dtype); z=(e*m).float(); z=z*(e.float().norm(dim=-1,keepdim=True)/z.norm(dim=-1,keepdim=True).clamp_min(1e-8)); z=z*self.gain[r].exp()[...,None]
  groups=self.role_groups[r]; out=[]
  for g in range(self.groups):
   selected=(groups==g); v=(z*selected[...,None]).sum(1); desired=(e.float().norm(dim=-1)*selected).sum(1)/selected.sum(1).clamp_min(1); v=v*desired[:,None]/v.norm(dim=-1,keepdim=True).clamp_min(1e-8); out.append(v)
  return torch.stack(out,dim=1)

def parse_number(s):
 try: v=float(s); return v if math.isfinite(v) else None
 except (TypeError,ValueError): return None

def matches(ref,pred,tol):
 i=j=n=0; a=sorted(ref); b=sorted(pred)
 while i<len(a) and j<len(b):
  if abs(a[i]-b[j])<=tol+1e-9: n+=1;i+=1;j+=1
  elif a[i]<b[j]: i+=1
  else: j+=1
 return n

def score(x,txt):
 t=x['task']; gold=x['gold']; s=txt.strip(); number=r'[-+]?(?:\d+(?:\.\d+)?|\.\d+)'; vals=[]
 if t=='compare':
  ok=s in ('A','B'); m=re.search(r'\b[AB]\b',s); recover=m.group() if m else None
  return {'valid':ok,'exact':float(ok and s==gold),'recoverable_exact':float(recover==gold),'primary':float(ok and s==gold)}
 if t=='list':
  try:
   arr=json.loads(s); ok=isinstance(arr,list) and all(type(v) in (int,float) and math.isfinite(v) for v in arr); vals=[float(v) for v in arr] if ok else []; ok=ok and vals==sorted(vals) and len(vals)==len(set(vals))
  except (ValueError,TypeError): ok=False
  recovered=[float(v) for v in re.findall(number,s)]; refs=[i/50 for i in gold]
  exact=float(ok and len(vals)==len(refs) and all(abs(a-b)<1e-6 for a,b in zip(vals,refs)))
  result={'valid':ok,'exact':exact,'recoverable_exact':float(len(recovered)==len(refs) and all(abs(a-b)<1e-6 for a,b in zip(recovered,refs))),'pred_count':len(vals),'ref_count':len(refs)}
  for ms in (0,20,50,70):
   for mode,v in [('strict',vals if ok else []),('recoverable',recovered)]:
    n=matches(refs,v,ms/1000); result[f'{mode}_f{ms}']=2*n/(len(refs)+len(v)) if len(refs)+len(v) else 1.
  result['primary']=result['strict_f50'];return result
 ok=re.fullmatch(number,s) is not None; v=parse_number(s) if ok else None; m=re.search(number,s); rv=parse_number(m.group()) if m else None; ref=gold[0]/50
 result={'valid':ok and v is not None,'exact':float(v is not None and abs(v-ref)<1e-6),'recoverable_exact':float(rv is not None and abs(rv-ref)<1e-6),'mae_ms':abs(v-ref)*1000 if v is not None else None}
 for ms in (20,50,70): result[f'within{ms}']=float(v is not None and abs(v-ref)<=ms/1000+1e-9)
 result['primary']=result['exact'];return result

def summarize(rows):
 means=lambda x:sum(x)/len(x) if x else None
 task={}; detailed={}
 for t in QUESTIONS:
  ss=[x for x in rows if x['task']==t]
  if not ss: continue
  task[t]=means([x['primary'] for x in ss]); detailed[t]={k:means([float(x[k]) for x in ss if x.get(k) is not None]) for k in ('valid','exact','recoverable_exact','mae_ms','within20','within50','within70','strict_f0','strict_f20','strict_f50','strict_f70','recoverable_f50','pred_count','ref_count') if any(k in x for x in ss)}
 bydur={}
 for d in sorted({x['duration'] for x in rows if x['duration'] is not None}): bydur[str(d)]={t:means([x['primary'] for x in rows if x['duration']==d and x['task']==t]) for t in ('point','list')}
 return {'task_primary':task,'task_metrics':detailed,'by_duration':bydur,'strict_valid':means([float(x['valid']) for x in rows]),'mean_input_positions':means([x['input_positions'] for x in rows]),'eos_rate':means([float(x['eos_seen']) for x in rows if 'eos_seen' in x]),'cap_rate':means([float(x['hit_cap']) for x in rows if 'hit_cap' in x])}

def passes(m,b,drop,minbase):
 # Fail closed if the full-text oracle itself is unreliable. All four tasks must pass.
 return all(b['task_primary'].get(t,0)>=minbase and m['task_primary'].get(t,0)>=b['task_primary'][t]-drop for t in b['task_primary'])

def bootstrap_report(out,seed):
 records=collections.defaultdict(dict)
 for line in (out/'predictions.jsonl').read_text().splitlines():
  x=json.loads(line); records[x['split'],x['condition']][x['id']]=x
 rr=random.Random(seed); result=[]
 for (split,cond),v in records.items():
  b=records.get((split,'baseline'),{})
  if cond=='baseline' or not b: continue
  for t in QUESTIONS:
   dif=[x['primary']-b[i]['primary'] for i,x in v.items() if i in b and x['task']==t]
   if not dif: continue
   n=len(dif); samples=sorted(sum(rr.choices(dif,k=n))/n for _ in range(2000)); result.append({'split':split,'condition':cond,'task':t,'n':n,'difference':sum(dif)/n,'ci95':[samples[50],samples[1949]]})
 (out/'paired_bootstrap.json').write_text(json.dumps(result,indent=2))

def main():
 a=args()
 if a.smoke: a.budgets='2048,512';a.modes='shared';a.warmup=1;a.steps_per_stage=2;a.eval_per_task=2;a.dense_per_task=1;a.dense_durations='5';a.random_reps=1;a.no_merge=True
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if (out/'predictions.jsonl').exists(): raise SystemExit('Output already contains predictions. Use a fresh --out directory to avoid mixing runs.')
 torch.manual_seed(a.seed); pool,val,test,ext,dense=datasets(a); (out/'config.json').write_text(json.dumps(vars(a),indent=2)); (out/'panels.json').write_text(json.dumps({'train_values':pool,'val':val,'test':test,'extrapolation':ext,'dense':dense}))
 if a.data_only: print('Synthetic panels constructed successfully.');return
 r=Runner(a); base=r.evaluate('baseline',val); baseline_ok=all(v>=a.min_baseline for v in base['task_primary'].values()); print('Full text oracle gate:',baseline_ok,flush=True)
 budgets=sorted(set(int(x) for x in a.budgets.split(',') if 0<int(x)<r.d),reverse=True); allrows=[]
 for mode in a.modes.split(','):
  if mode not in ('shared','role'):raise ValueError(mode)
  allrows+=r.optimize_mask(mode,pool,val,base,budgets)
 # Only validation determines promotion. Retain best passing sparsity per mask mode;
 # if no pass, test best-performing stage as a diagnostic, never call it a success.
 chosen=[]; selection={}
 for mode in a.modes.split(','):
  rows=[z for z in allrows if z[0].startswith(mode+'_')]; passing=[z for z in rows if passes(z[1],base,a.max_drop,a.min_baseline)]
  if not rows:continue
  best=min(passing,key=lambda x:x[2]) if passing else max(rows,key=lambda x:sum(x[1]['task_primary'].values()))
  chosen.append(best[0]);selection[mode]={'condition':best[0],'k':best[2],'passed_val_gate':bool(passing)}
 (out/'selection.json').write_text(json.dumps({'baseline_gate':baseline_ok,'selection':selection,'training_seconds':r.train_times},indent=2))
 for split,panel in [('test',test),('extrapolation',ext),('dense',dense)]:
  r.evaluate('baseline',panel,split=split,batch=1 if split=='dense' else None)
  for name in chosen[:a.dense_top] if split=='dense' else chosen:
   r.evaluate(name,panel,r.masks[name],split=split,batch=1 if split=='dense' else None)
   for cn,cm in r.eval_masks.items():
    if cn.startswith(name+'_') and (split!='dense' or cn.endswith('random0')): r.evaluate(cn,panel,cm,split=split,batch=1 if split=='dense' else None)
 # Merge only if validation selects a sufficiently sparse ROLE mask; this is a deliberately
 # restricted, new disjoint-role packing test, not a rerun of the failed continuous MLP/KD.
 merge_status='skipped: --no-merge or no role-mask passing gate with k <= width/6'
 if not a.no_merge and 'role' in selection and selection['role']['passed_val_gate'] and selection['role']['k']<=r.d//6:
  name=selection['role']['condition']; checkpoint=torch.load(out/f'{name}.pt',map_location=r.device); merge_status='attempted'
  for groups in (2,1):
   mn=f'packed_{groups}'; pack=Packed(r.masks[name],checkpoint['scores'],groups,a.norm).to(r.device); r.evaluate(mn+'_unmerged_disjoint',val,mask=pack.support); r.evaluate(mn+'_init',val,merge=pack)
   opt=torch.optim.Adam([pack.gain],lr=.025)
   for step in range(a.merge_steps):
    opt.zero_grad(set_to_none=True); loss=r.loss(r.train_batch(pool),merge=pack);loss.backward();opt.step();r.curve.write(json.dumps({'condition':mn,'step':step,'loss':float(loss.detach())})+'\n')
   torch.save(pack.state_dict(),out/f'{mn}.pt'); v=r.evaluate(mn,val,merge=pack)
   if passes(v,base,a.max_drop,a.min_baseline):
    for split,panel in [('test',test),('extrapolation',ext),('dense',dense)]: r.evaluate(mn,panel,merge=pack,split=split,batch=1 if split=='dense' else None)
 (out/'merge_status.txt').write_text(merge_status+'\n'); r.raw.close();r.curve.close();bootstrap_report(out,a.seed)
 report=['# Frozen-Qwen timestamp pruning','',f'Full-text validation gate: {baseline_ok}. Selection based only on validation; test wording and sparse values held out.','',f'Norm policy: {a.norm}. All Qwen parameters frozen. Feature masking retains sequence length; only packing reduces positions.','', '| Condition | Split | Scalar exact | Point exact | Earlier A/B | List F50 | Valid | Positions |','|---|---|---:|---:|---:|---:|---:|---:|']
 for m in r.metrics:
  v=m['task_primary']; report.append('| '+ ' | '.join([m['condition'],m['split']]+[f'{v[t]:.3f}' if t in v else '—' for t in ('scalar','point','compare','list')]+[f"{m['strict_valid']:.3f}",f"{m['mean_input_positions']:.1f}"])+' |')
 report+=['', '## Independent short-panel gate (descriptive; not formal noninferiority)', '']
 testbase=next(x for x in r.metrics if x['condition']=='baseline' and x['split']=='test')
 for name in chosen:
  tm=next(x for x in r.metrics if x['condition']==name and x['split']=='test'); report.append(f'- {name}: {passes(tm,testbase,a.max_drop,a.min_baseline)} (same {a.max_drop:.1%} tolerance and {a.min_baseline:.1%} baseline floor as validation).')
 report+=['',f'Packing: {merge_status}.','', 'See selection.json, metrics.json (duration and metric breakdown), paired_bootstrap.json, predictions.jsonl and training.jsonl. Small panels provide screening evidence, not a noninferiority proof. Dense target timestamps are held out but non-target addresses may overlap training. No audio evaluated.']
 (out/'REPORT.md').write_text('\n'.join(report)+'\n');print(f'Finished. Results: {out.resolve()}',flush=True)

if __name__=='__main__': main()
