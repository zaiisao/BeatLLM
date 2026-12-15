#!/usr/bin/env python3
"""Follow-up: magnitude pruning, residual anchor optimization, relational grounding.
Standalone; optional real-audio phase uses the canonical BeatLLM repository.
No model weights changed. Run --help. Offline by default.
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
 p.add_argument('--model',default='Qwen/Qwen3.5-9B'); p.add_argument('--revision',default='c202236235762e1c871ad0ccb60c8ee5ba337b9a'); p.add_argument('--out',default='timestamp_residual_results')
 p.add_argument('--device',default='cuda:0'); p.add_argument('--allow-download',action='store_true'); p.add_argument('--seed',type=int,default=20261215)
 p.add_argument('--batch-size',type=int,default=2); p.add_argument('--eval-batch',type=int,default=4); p.add_argument('--eval-per-task',type=int,default=24); p.add_argument('--dense-per-task',type=int,default=3); p.add_argument('--dense-durations',default='5,10,20,30'); p.add_argument('--norm',choices=['match','raw'],default='match')
 p.add_argument('--magnitude-budgets',default='512,256,128'); p.add_argument('--steps',type=int,default=160); p.add_argument('--lr',type=float,default=.003); p.add_argument('--rel-per-task',type=int,default=32); p.add_argument('--radius',type=float,default=.30); p.add_argument('--reg',type=float,default=.1); p.add_argument('--numeric-weight',type=float,default=.5)
 p.add_argument('--arms',default='char,role,complement512,sparse256'); p.add_argument('--skip-magnitude',action='store_true'); p.add_argument('--skip-synthetic',action='store_true'); p.add_argument('--data-only',action='store_true')
 p.add_argument('--audio-checkpoint'); p.add_argument('--train-manifest'); p.add_argument('--dev-manifest'); p.add_argument('--cache-root'); p.add_argument('--audio-steps',type=int,default=120); p.add_argument('--audio-train-crops',type=int,default=160); p.add_argument('--audio-val-crops',type=int,default=16); p.add_argument('--audio-test-crops',type=int,default=40); p.add_argument('--audio-max-seconds',type=float,default=5.0); p.add_argument('--audio-arms',default='role,complement512'); p.add_argument('--skip-audio',action='store_true'); p.add_argument('--smoke',action='store_true'); return p.parse_args()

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
  self.tok=tok; self.cache={}; self.templates={}; self.markers={x:self.enc(' '+x+'\n') for x in ['TARGET','REST','BEAT','DOWNBEAT','A','B']}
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
 def dynamic_template(self,question):
  user='All timestamps are decimal seconds, not minutes:seconds. DOWNBEAT is also a beat. Records:\nEVIDENCEPLACEHOLDER\n'+question
  try: txt=self.tok.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  except TypeError: txt=self.tok.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
  pre,post=txt.split('EVIDENCEPLACEHOLDER'); return self.enc(pre),self.enc(post)
 def encode(self,x,train=False,merge=0):
  pre,post=self.dynamic_template(x['question']) if 'question' in x else self.templates[x['task'],x['q']]; ids=list(pre); roles=[-1]*len(ids); spans=[]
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
   ix=roles>=0; emb=emb.clone()
   if isinstance(mask,torch.nn.Module): emb[ix]=mask(emb[ix],ids[ix],roles[ix])
   else:
    rid=roles[ix] if mask.shape[0]>1 else torch.zeros_like(roles[ix]); emb[ix]=self.mask_emb(emb[ix],mask[rid])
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
  clear_rope(self.model); out=self.model(**kwargs); logits=out.logits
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
   clear_rope(self.model); out=self.model.generate(inputs_embeds=emb,attention_mask=att,max_new_tokens=cap,**self.gen_args)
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
   w=csv.DictWriter(f,fieldnames=['condition','split','n','scalar','point','compare','list',*REL,'beat_list','downbeat_list','strict_valid','mean_input_positions','seconds']); w.writeheader()
   for m in self.metrics: w.writerow({**{k:m[k] for k in ('condition','split','n','strict_valid','mean_input_positions','seconds')},**m['task_primary']})
 def train_batch(self,pool):
  return [make_example(self.rng,self.rng.choice(list(QUESTIONS)),pool,0,mini=self.rng.random()<.15) for _ in range(self.a.batch_size)]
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
 for t in sorted({x['task'] for x in rows}):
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
  base_name='audio_original' if split.startswith('audio_') else 'baseline'; b=records.get((split,base_name),{})
  if cond==base_name or not b: continue
  for t in sorted({x['task'] for x in v.values()}):
   clusters=collections.defaultdict(list)
   for i,x in v.items():
    if i not in b or x['task']!=t:continue
    key=x.get('recording_id') or (i.rsplit('-',1)[0] if split.startswith('rel_') else i); clusters[key].append(x['primary']-b[i]['primary'])
   if not clusters:continue
   dif=[z for v in clusters.values() for z in v]; groups=list(clusters.values()); n=len(dif); samples=[]
   for _ in range(2000):
    sample=[z for g in rr.choices(groups,k=len(groups)) for z in g];samples.append(sum(sample)/len(sample))
   samples.sort();result.append({'split':split,'condition':cond,'task':t,'n':n,'clusters':len(groups),'difference':sum(dif)/n,'ci95':[samples[50],samples[1949]]})
 (out/'paired_bootstrap.json').write_text(json.dumps(result,indent=2))


# Qwen3.5 multimodal models cache rotary-position deltas across generate/forward.
# Clear ONLY that transient state, not any learned parameter or KV-cache implementation.
def clear_rope(model):
 for obj in (model,getattr(model,'model',None),getattr(getattr(model,'model',None),'language_model',None)):
  if obj is not None and hasattr(obj,'rope_deltas'): obj.rope_deltas=None

REL=('previous','next','previous_db','next_db','interval','bar_position')

def question(task,q,variant=0):
 t=stamp(q)
 phrases={
 'previous':(f'At what time is the last beat strictly before {t} seconds?',f'Give the timestamp of the beat immediately preceding {t} seconds.'),
 'next':(f'At what time is the first beat strictly after {t} seconds?',f'Give the timestamp of the beat immediately following {t} seconds.'),
 'previous_db':(f'At what time is the last downbeat strictly before {t} seconds?',f'Give the timestamp of the closest earlier downbeat relative to {t} seconds.'),
 'next_db':(f'At what time is the first downbeat strictly after {t} seconds?',f'Give the timestamp of the closest later downbeat relative to {t} seconds.'),
 'interval':(f'What is the time in seconds between the beat immediately before and the beat immediately after {t} seconds?',f'Compute the inter-beat duration spanning {t} seconds, using the closest beat on either side.'),
 'bar_position':(f'What is the one-based position within its bar of the beat immediately before {t} seconds? Count the downbeat as position 1.',f'Count beats from the most recent downbeat through the last beat before {t} seconds, including both endpoints (count once if identical).')}
 return phrases[task][variant] + (' Return only the integer.' if task=='bar_position' else ' Return only a number of seconds with two decimal places.')

def relational_target(task,b,d,q):
 before=[v for v in b if v<q]; after=[v for v in b if v>q]; db0=[v for v in d if v<q]; db1=[v for v in d if v>q]
 if task=='previous': return before[-1] if before else None
 if task=='next': return after[0] if after else None
 if task=='previous_db': return db0[-1] if db0 else None
 if task=='next_db': return db1[0] if db1 else None
 if task=='interval': return after[0]-before[-1] if before and after else None
 if task=='bar_position' and before and db0 and db0[-1] in b: return 50*sum(db0[-1]<=v<=before[-1] for v in b)
 return None

def rel_example(rng,task,split,idx,variant=0,dense=False):
 # New rhythms, not new individual digit IDs. Held-out tempo and meter ranges in OOD.
 # Every pair has identical duration, first/last beat, beat count, query and total IBI.
 for _ in range(500):
  n=rng.randint(9,15); meter=rng.choice([2,3,4] if split!='rel_ood' else [5,6,7]); offset=rng.randint(5,130)
  tempo=rng.randint(18,34) if split!='rel_ood' else rng.randint(38,56)
  b=[offset]
  for j in range(n-1): b.append(b[-1]+max(10,tempo+rng.randint(-5,5)))
  d=b[::meter]; q=rng.randint(b[1]+1,b[-2]-1)
  if q in b: continue
  gold=relational_target(task,b,d,q)
  if gold is None: continue
  # Move one interior event, or change metrical labels while keeping beats fixed.
  candidates=[]
  if task=='bar_position':
   for shift in range(1,meter):
    nd=b[shift::meter]; g=relational_target(task,b,nd,q)
    if g is not None and g!=gold and len(nd)==len(d): candidates.append((b.copy(),nd))
  else:
   for j in range(1,len(b)-1):
    for delta in (-7,-4,4,7):
     bb=b.copy();bb[j]+=delta
     if not bb[j-1]<bb[j]<bb[j+1] or q in bb: continue
     dd=bb[::meter];g=relational_target(task,bb,dd,q)
     if g is not None and g!=gold: candidates.append((bb,dd))
  if not candidates: continue
  bb,dd=rng.choice(candidates); end=b[-1]+10
  # Same timestamp addresses on both sides of each counterfactual; only labels change.
  support=set(b)|set(bb)|{0,end}
  if dense: support=set(range(end+1))
  else: support.update(rng.sample(range(end+1),min(12,end+1)))
  pair=[]
  for k,(beats,downs) in enumerate(((b,d),(bb,dd))):
   g=relational_target(task,beats,downs,q); rows=[(v,'DOWNBEAT' if v in downs else 'BEAT' if v in beats else 'REST') for v in sorted(support)]
   pair.append(dict(id=f'{split}-{task}-{idx:04d}-{k}',pair=f'{split}-{task}-{idx:04d}',task=task,q=variant,question=question(task,q,variant),rows=rows,gold=[g],answer=str(g//50) if task=='bar_position' else stamp(g),duration=None,beats=beats,downbeats=downs,query=q))
  return pair
 raise RuntimeError(f'Could not construct {task} pair')

def rel_panel(seed,split,n,variant):
 rr=random.Random(seed); return [x for task in REL for i in range(n) for x in rel_example(rr,task,split,i,variant)]

class Residual(torch.nn.Module):
 """Anchor-only, zero-init residual, shared by character and optionally decimal role.
 Radius bounds RMS direction changes relative to native token norm; no weight-table edits.
 Sparse branch starts at a magnitude mask; complement branch retains full native base.
 """
 def __init__(self,r,mode):
  super().__init__(); self.mode=mode; self.radius=r.a.radius; self.norm_policy=r.a.norm
  chars='0123456789.:'; ids=[r.codec.enc(c)[0] for c in chars]; self.register_buffer('ids',torch.tensor(ids,device=r.device)); self.register_buffer('lookup',torch.full((r.embedding.weight.shape[0],),-1,dtype=torch.long,device=r.device)); self.lookup[self.ids]=torch.arange(len(ids),device=r.device)
  n=1 if mode=='char' else len(ROLES)
  self.delta=torch.nn.Parameter(torch.zeros(n,len(ids),r.d,device=r.device)); support=torch.ones((n,r.d),device=r.device); base=support.clone()
  if mode=='complement512': support=1-r.magnitude(1,512).expand_as(support).clone()
  if mode=='sparse256': base=r.magnitude(1,256).expand_as(support).clone(); support=base.clone()
  if mode not in ('char','role','complement512','sparse256'): raise ValueError(mode)
  self.register_buffer('support',support); self.register_buffer('base',base)
 def forward(self,e,ids,roles):
  role=roles if self.delta.shape[0]>1 else torch.zeros_like(roles); char=self.lookup[ids]; native=e.float(); n=native.norm(dim=-1,keepdim=True).clamp_min(1e-8)
  z=native*self.base[role]
  if self.norm_policy=='match': z=z*n/z.norm(dim=-1,keepdim=True).clamp_min(1e-8)
  # Project relative correction into an L2 ball. At delta=0 output equals native (or fixed sparse baseline).
  d=self.delta[role,char]*self.support[role]; d=d*(self.radius*n/d.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
  return (z+d).to(e.dtype)
 def regularizer(self,r):
  norms=r.embedding(self.ids).detach().float().norm(dim=-1).clamp_min(1e-8)
  return ((self.delta*self.support[:,None,:]).square().sum(-1)/norms[None,:].square()).mean()
 def project(self,r):
  with torch.no_grad():
   self.delta.mul_(self.support[:,None,:]); n=r.embedding(self.ids).detach().float().norm(dim=-1)[None,:,None]; self.delta.mul_((self.radius*n/self.delta.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1.))

def numeric_batch(r,pool,rng):
 return [make_example(rng,rng.choice(list(QUESTIONS)),pool,0) for _ in range(r.a.batch_size)]

def write_json(path,obj): path.write_text(json.dumps(obj,indent=2)+'\n')

def report(r,extra=None):
 rows=['# Frozen Qwen anchor adaptation follow-up','','All Qwen weights frozen. Original anchor token count retained. Synthetic results are not evidence of real-audio improvement. Numeric gates are descriptive, not formal noninferiority.','','| Condition | Panel | Task | Primary score | N (panel) |','|---|---|---|---:|---:|']
 for m in r.metrics:
  for t,v in m['task_primary'].items(): rows.append(f"| {m['condition']} | {m['split']} | {t} | {v:.4f} | {m['n']} |")
 rows+=['','Primary score: strict exact for scalar/relational, F50 for JSON lists. See raw predictions and per-task metrics.','Counterfactual both-correct rates are in pair_metrics.json.','Audio annotations are supervision only; frozen adapter retained; frame-level (quantized) gold, not official continuous-time benchmark.']
 if extra: rows+=['','## Run notes','',*extra]
 (r.out/'REPORT.md').write_text('\n'.join(rows)+'\n')

def pair_metrics(r):
 groups=collections.defaultdict(dict)
 for line in (r.out/'predictions.jsonl').read_text().splitlines():
  x=json.loads(line)
  if x['split'] not in ('rel_val','rel_test','rel_ood','rel_dense'): continue
  groups[x['condition'],x['split'],x['task']].setdefault(x['id'].rsplit('-',1)[0],[]).append(x)
 result=[]
 for (c,s,t),g in groups.items():
  pairs=[v for v in g.values() if len(v)==2]
  if pairs: result.append(dict(condition=c,split=s,task=t,n_pairs=len(pairs),both_correct=sum(all(x['exact'] for x in v) for v in pairs)/len(pairs)))
 write_json(r.out/'pair_metrics.json',result)


def audio_rows(path,expected,a):
 # Group tasks on the same crop; prefer explicit beat/downbeat annotations over aliases.
 rows=[json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]; grouped={}
 for row in rows:
  if row.get('split')!=expected: raise ValueError(f'{path}: expected only {expected} rows, got {row.get("split")}')
  if str(row.get('corpus','')).lower()=='gtzan' or 'gtzan' in str(row.get('recording_id','')).lower(): raise ValueError('Sealed GTZAN prohibited')
  if row.get('target_frames') is None: continue
  key=(str(row['recording_id']),int(row.get('start_frame',0)),str(row.get('feature_cache','')))
  duration=float(row.get('crop_duration_s',row.get('duration_s',a.audio_max_seconds)))
  if not 0<duration<=a.audio_max_seconds+1e-6: continue
  b=sorted(set(int(x) for x in row['target_frames'])); d=row.get('target_downbeat_frames'); pos=row.get('beat_values',row.get('beat_positions'))
  if d is None and pos is not None and len(pos)==len(b): d=[i for i,p in zip(b,pos) if int(p)==1]
  if str(row.get('task',''))=='downbeat_list' and d is None: continue
  if len(b)<3 or d is None: continue
  d=sorted(set(int(x) for x in d)); b=sorted(set(b)|set(d));
  if not d: continue
  grouped.setdefault(key,dict(row=row,beats=b,downbeats=d,duration=duration))
 return list(grouped.values())

def audio_examples(crops,seed,split,variant):
 rr=random.Random(seed); result=[]
 for i,c in enumerate(crops):
  b=c['beats']; d=c['downbeats']; qvals=[j for j in range(b[0]+1,b[-1]) if j not in b]
  for task in REL:
   choices=[(q,relational_target(task,b,d,q)) for q in qvals]; choices=[(q,g) for q,g in choices if g is not None]
   if not choices: continue
   q,g=rr.choice(choices);result.append(dict(id=f'{split}-{i}-{task}',task=task,question=question(task,q,variant),gold=[g],answer=str(g//50) if task=='bar_position' else stamp(g),query=q,crop=c,duration=c['duration']))
  for task,events in [('beat_list',b),('downbeat_list',d)]:
   result.append(dict(id=f'{split}-{i}-{task}',task=task,question=f'List all {"downbeat" if task=="downbeat_list" else "beat"} timestamps in this excerpt in ascending order, in seconds to two decimal places. Return only a JSON array of numbers.',gold=events,answer=answer('list',events),crop=c,duration=c['duration']))
 return result

class AudioRunner:
 def __init__(self,r):
  from beatllm.adapters.multistream import FullResolutionRhythmAdapter
  from beatllm.backbones.qwen import QwenBackbone
  from beatllm.model import BeatLLM
  from beatllm.representations.temporal import AnchorConfig
  from beatllm.training import load_checkpoint,sha256_file
  from beatllm.data.datasets import model_input_row
  from beatllm.data.features import load_features_for_row
  import beatllm.representations.temporal as temporal
  self.r=r; self.temporal=temporal; self.original=temporal._timestamp_embeddings; self.load_features=load_features_for_row; self.model_input_row=model_input_row
  actual=sha256_file(r.a.audio_checkpoint); expected='36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d'
  if actual!=expected: raise RuntimeError(f'Expected O2-250 checkpoint {expected}, got {actual}')
  backbone=QwenBackbone(r.model,r.tok,r.a.model,r.a.revision,torch.bfloat16)
  adapter=FullResolutionRhythmAdapter(1024,101,536,r.d,256,8,2).to(r.device);load_checkpoint(r.a.audio_checkpoint,adapter=adapter,strict=True);adapter.requires_grad_(False).eval();self.model=BeatLLM(adapter,backbone,AnchorConfig()).eval(); self.features=collections.OrderedDict()
 def get_features(self,crop):
  row=crop['row']; key=(str(row['recording_id']),int(row.get('start_frame',0)),str(row.get('feature_cache','')))
  if key not in self.features:
   self.features[key]=self.load_features(self.model_input_row(row),cache_root=self.r.a.cache_root,device=self.r.device)
   if len(self.features)>8:self.features.popitem(last=False)
  return self.features[key]
 def prompt(self,x,editor=None,condition='actual',donor=None):
  r=self.r; f=self.get_features(x['crop']); df=self.get_features(donor) if donor else None
  if editor is None:return self.model.build_input(f,x['question'],condition=condition,donor_features=df)
  # Use the actual repository assembly and stable sorting. Intercept ONLY native anchor IDs.
  def patched(frame_count,tokenizer,embed_tokens,config,device,neutral_anchor_token_id):
   roles=torch.tensor([v for i in range(frame_count) for v in r.codec.anchor(i)[1]],device=device)
   def edit(ids):
    z=embed_tokens(ids).detach(); assert len(ids)==len(roles)
    return editor(z,ids,roles) if isinstance(editor,torch.nn.Module) else r.mask_emb(z,editor[roles if editor.shape[0]>1 else torch.zeros_like(roles)])
   return self.original(frame_count,tokenizer,edit,config,device,neutral_anchor_token_id)
  self.temporal._timestamp_embeddings=patched
  try:return self.model.build_input(f,x['question'],condition=condition,donor_features=df)
  finally:self.temporal._timestamp_embeddings=self.original
 def loss(self,x,editor):
  r=self.r; p=self.prompt(x,editor); ids=r.codec.enc(x['answer']); ids=ids+([r.tok.eos_token_id] if r.tok.eos_token_id is not None else []); ids=torch.tensor(ids,device=r.device)[None]; emb=torch.cat([p.inputs_embeds,r.embedding(ids).detach()],dim=1); att=torch.ones(emb.shape[:2],dtype=torch.long,device=r.device)
  start=p.inputs_embeds.shape[1]-1; pos=torch.arange(start,start+ids.shape[1],device=r.device); kw=dict(inputs_embeds=emb,attention_mask=att,use_cache=False,return_dict=True)
  if r.keep:kw[r.keep]=pos
  clear_rope(r.model); logits=r.model(**kw).logits
  if logits.shape[1]!=len(pos):logits=logits[:,pos]
  return F.cross_entropy(logits.float().flatten(0,1),ids.flatten())
 @torch.no_grad()
 def evaluate(self,name,panel,editor=None,split='audio_val',condition='actual'):
  r=self.r; start=time.time(); results=[]
  for x in panel:
   p=self.prompt(x,editor,condition); cap=max(24,8*len(x['gold'])+12) if x['task'].endswith('_list') else 16
   clear_rope(r.model); out=r.model.generate(inputs_embeds=p.inputs_embeds,attention_mask=p.attention_mask,max_new_tokens=cap,**r.gen_args); txt=r.tok.decode(out[0],skip_special_tokens=True).strip(); m=score({**x,'task':'list' if x['task'].endswith('_list') else x['task']},txt)
   row=dict(condition=name,split=split,id=x['id'],task=x['task'],duration=x['duration'],gold=x['gold'],answer=x['answer'],prediction=txt,input_positions=p.inputs_embeds.shape[1],recording_id=x['crop']['row']['recording_id'],**m); r.raw.write(json.dumps(row)+'\n');results.append(row)
  summary=summarize(results);summary.update(condition=name,split=split,n=len(results),seconds=round(time.time()-start,3));r.metrics.append(summary);r.save_metrics(); print(name,split,summary['task_primary'],flush=True);return summary

def run_audio(r,pool,original_val,original_test,original_ext,notes):
 a=r.a
 if a.skip_audio or not all((a.audio_checkpoint,a.train_manifest,a.dev_manifest)):
  notes.append('Audio phase not run: --skip-audio or missing explicit O2-250 checkpoint/train/dev manifest arguments.');return
 ar=AudioRunner(r); train=audio_rows(a.train_manifest,'train',a);dev=audio_rows(a.dev_manifest,'development',a)
 def rec(c):return str(c['row']['recording_id'])
 if {rec(c) for c in train}&{rec(c) for c in dev}:raise ValueError('Train/development recording overlap')
 rr=random.Random(a.seed+888);rr.shuffle(train);rr.shuffle(dev); train=train[:a.audio_train_crops]
 # Group by recording; no validation/test recording overlap even with multiple crops.
 dev_rec=list(dict.fromkeys(rec(c) for c in dev)); val_ids=set(dev_rec[:a.audio_val_crops]);test_ids=set(dev_rec[a.audio_val_crops:a.audio_val_crops+a.audio_test_crops]);val=[c for c in dev if rec(c) in val_ids][:a.audio_val_crops];test=[c for c in dev if rec(c) in test_ids][:a.audio_test_crops]
 if not train or not val or not test:raise ValueError(f'Insufficient eligible annotated crops: {len(train)}, {len(val)}, {len(test)}')
 tr=audio_examples(train,a.seed+100,'audio_train',0); va=audio_examples(val,a.seed+101,'audio_val',0); te=audio_examples(test,a.seed+102,'audio_test',1)
 write_json(r.out/'audio_panel_ids.json',{k:[dict(id=x['id'],recording_id=rec(x['crop']),start_frame=x['crop']['row'].get('start_frame'),question=x['question'],gold=x['gold']) for x in p] for k,p in [('train',tr),('val',va),('test',te)]})
 base=ar.evaluate('audio_original',va);ar.evaluate('audio_original',te,split='audio_test');ar.evaluate('audio_time_only',te,split='audio_test',condition='time_only')
 # Same training schedule for each arm. Start directly from native O2 anchor embeddings.
 rr=random.Random(a.seed+777); schedule=[rr.choice(tr) for _ in range(a.audio_steps)]; num_schedule=[numeric_batch(r,pool,rr) for _ in schedule]; selection=[]
 for mode in a.audio_arms.split(','):
  ed=Residual(r,mode); opt=torch.optim.Adam([ed.delta],lr=a.lr)
  for step,(x,nb) in enumerate(zip(schedule,num_schedule)):
   opt.zero_grad(set_to_none=True);loss=ar.loss(x,ed);loss.backward(); value=float(loss.detach());nl=r.loss(nb,mask=ed); (a.numeric_weight*nl+a.reg*ed.regularizer(r)).backward();torch.nn.utils.clip_grad_norm_([ed.delta],1.);opt.step();ed.project(r)
   r.curve.write(json.dumps(dict(condition='audio_'+mode,step=step,rhythm_loss=value,numeric_loss=float(nl.detach())))+'\n')
   if (step+1)%20==0:print('audio',mode,step+1,value,flush=True)
  torch.save(ed.state_dict(),r.out/f'audio_{mode}.pt'); numeric=r.evaluate('audio_'+mode,original_val,mask=ed,split='val');v=ar.evaluate('audio_'+mode,va,ed);selection.append((mode,v,numeric))
  r.evaluate('audio_'+mode,original_test,mask=ed,split='test');r.evaluate('audio_'+mode,original_ext,mask=ed,split='extrapolation');ar.evaluate('audio_'+mode,te,ed,split='audio_test');ar.evaluate('audio_'+mode+'_time_only',te,ed,split='audio_test',condition='time_only');report(r,notes)
 notes.append(f'Audio phase: {len(train)} train, {len(val)} validation, {len(test)} held-out development crops, recording-disjoint. All corrections trained from native anchors, no adapter updates. Time-only controls zero musical latents; no audio donor experiment in this run. No independent test data. All audio arms reported without test-based selection.')

def main():
 a=args()
 if a.smoke:a.eval_per_task=2;a.dense_per_task=1;a.dense_durations='5';a.rel_per_task=1;a.steps=2;a.audio_steps=2;a.audio_train_crops=4;a.audio_val_crops=2;a.audio_test_crops=2;a.magnitude_budgets='256';a.arms='role';a.audio_arms='role'
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if (out/'predictions.jsonl').exists():raise SystemExit('Use a fresh output directory; refusing mixed predictions.')
 torch.manual_seed(a.seed);pool,val,test,ext,dense=datasets(a)
 relval=rel_panel(a.seed+31,'rel_val',a.rel_per_task,0);reltest=rel_panel(a.seed+32,'rel_test',a.rel_per_task,1);relood=rel_panel(a.seed+33,'rel_ood',max(1,a.rel_per_task//2),1)
 rr=random.Random(a.seed+34);reldense=[x for t in REL for i in range(max(1,a.dense_per_task)) for x in rel_example(rr,t,'rel_dense',i,1,True)]
 write_json(out/'config.json',vars(a));write_json(out/'panels.json',dict(train_values=pool,val=val,test=test,extrapolation=ext,dense=dense,rel_val=relval,rel_test=reltest,rel_ood=relood,rel_dense=reldense))
 if a.data_only:print('Constructed panels.');return
 r=Runner(a);notes=[]; base={}
 # Same seed and original panel parameters reproduce the prior pruning panel.
 for split,p in [('val',val),('test',test),('extrapolation',ext),('dense',dense)]:
  base[split]=r.evaluate('baseline',p,split=split,batch=1 if split=='dense' else None)
  if not a.skip_magnitude:
   for k in map(int,a.magnitude_budgets.split(',')):
    for mode,n in [('shared',1),('role',len(ROLES))]:
     mask=r.magnitude(n,k);r.evaluate(f'{mode}_k{k}_magnitude',p,mask=mask,split=split,batch=1 if split=='dense' else None)
  report(r,notes)
 if not a.skip_synthetic:
  for split,p in [('rel_val',relval),('rel_test',reltest),('rel_ood',relood),('rel_dense',reldense)]:r.evaluate('baseline',p,split=split,batch=1 if split=='rel_dense' else None)
  # Also measure the sparse starting point on relational tasks (no training).
  sparse=Residual(r,'sparse256');r.evaluate('sparse256_init',relval,mask=sparse,split='rel_val');r.evaluate('sparse256_init',reltest,mask=sparse,split='rel_test')
  # Frozen Qwen, same data order, same optimizer budget, no adapter/audio information.
  rr=random.Random(a.seed+202); schedule=[]
  for step in range(a.steps):
   task=REL[step%len(REL)];pair=rel_example(rr,task,'rel_train',step,0);batch=pair[:a.batch_size]
   if a.batch_size==1:batch=[pair[step%2]]
   schedule.append((batch,numeric_batch(r,pool,rr)))
  selection={}
  for mode in a.arms.split(','):
   ed=Residual(r,mode);opt=torch.optim.Adam([ed.delta],lr=a.lr)
   for step,(batch,nb) in enumerate(schedule):
    opt.zero_grad(set_to_none=True);loss=r.loss(batch,mask=ed);loss.backward();nl=r.loss(nb,mask=ed);(a.numeric_weight*nl+a.reg*ed.regularizer(r)).backward();torch.nn.utils.clip_grad_norm_([ed.delta],1.);opt.step();ed.project(r)
    r.curve.write(json.dumps(dict(condition=mode,step=step,rhythm_loss=float(loss.detach()),numeric_loss=float(nl.detach())))+'\n')
    if (step+1)%20==0:print(mode,step+1,float(loss.detach()),flush=True)
   torch.save(ed.state_dict(),out/f'{mode}.pt');nv=r.evaluate(mode,val,mask=ed,split='val');rv=r.evaluate(mode,relval,mask=ed,split='rel_val');gate=passes(nv,base['val'],.02,.85); selection[mode]=dict(numeric_val_gate=gate,relational_val=rv['task_primary'])
   # Report all arms (including failures) on held-out short panels; dense only if numeric validation passes.
   for split,p in [('test',test),('extrapolation',ext),('rel_test',reltest),('rel_ood',relood)]:r.evaluate(mode,p,mask=ed,split=split)
   if gate:
    r.evaluate(mode,dense,mask=ed,split='dense',batch=1);r.evaluate(mode,reldense,mask=ed,split='rel_dense',batch=1)
   write_json(out/'selection.json',selection);pair_metrics(r);report(r,notes)
 try:run_audio(r,pool,val,test,ext,notes)
 except Exception as exc:
  import traceback
  (out/'audio_error.txt').write_text(traceback.format_exc());notes.append(f'Audio phase blocked: {type(exc).__name__}: {exc}');report(r,notes);pair_metrics(r);bootstrap_report(out,a.seed);raise
 pair_metrics(r);bootstrap_report(out,a.seed);report(r,notes);r.raw.close();r.curve.close(); print('Finished',out.resolve(),flush=True)

if __name__=='__main__':main()
