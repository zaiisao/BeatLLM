"""History interventions on the original full 30 second generation path."""
from history import *
def measure_full(b,x,m,p,events,prefix):
 xx,mm,pp=append_prefix(b,x,m,p,prefix)
 ids=encode(b.tokenizer,reference_text(events))+[b.eos_token_id]
 ex,em,ep=append_prefix(b,xx,mm,pp,ids[:-1])
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 h,_=forward(b,ex,em,ep)
 lo=xx.shape[1]-1;hs=h[0,lo:lo+len(ids)]
 lp=[]
 for i in range(0,len(ids),32):
  logits=b.model.lm_head(hs[i:i+32]).float()
  t=torch.tensor(ids[i:i+32],device=x.device)
  lp.extend((logits.gather(-1,t[:,None]).squeeze(-1)-torch.logsumexp(logits,-1)).cpu().tolist())
 del h,hs,logits
 g=generate_cached(b,xx,mm,pp,1200)
 torch.cuda.synchronize()
 return dict(reference_ids=ids,logp=lp,generation=g,wall_s=time.perf_counter()-start,
  peak_allocated_bytes=torch.cuda.max_memory_allocated(),input_tokens=xx.shape[1],prefix_tokens=len(prefix))
def main():
 plan=json.loads((D/'full_history_plan.json').read_text())
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 man={r['id']:r for r in read(OLD/'manifest.jsonl')}
 win=collections.defaultdict(list)
 for r in read(Path('experiments/overnight_rhythm_evidence/windows_B.jsonl')):win[r['id']]+=r['events']
 path=D/'full_history_raw.jsonl';source=hashlib.sha256((sha(D/'full_history_plan.json')+sha(Path(__file__))+sha(Path(__file__).with_name('history.py'))+sha(Path(__file__).with_name('run.py'))+sha(Path(__file__).with_name('core.py'))).encode()).hexdigest()
 old=read(path) if path.exists() else [];assert all(r['config']==source for r in old)
 done={r['key'] for r in old};assert len(done)==len(old)
 with torch.inference_mode():
  for rid in plan['ids']:
   r=man[rid]['rows']['joint_list'];f=load_feature_cache(r['feature_cache'],device='cuda:0')
   fl,ft,al,at=model.adapter_inputs(f)
   music=interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)
   x=with_music(b,music,r['question']);m=torch.ones(x.shape[:2],device=x.device,dtype=torch.long);p=positions(m)
   k0=rid+'|C0'
   if k0 in done:
    c0=next(v for v in read(path) if v['key']==k0)['generation']['ids']
   else:
    gen=generate_cached(b,x,m,p,1200);c0=gen['ids']
    append(path,dict(key=k0,config=source,id=rid,condition='C0',cut=None,generation=gen));done.add(k0)
   gold=GOLD[rid]
   for cut in plan['cuts']:
    own,oe=completed(b.tokenizer,c0,cut);before=[v for v in gold if v[0]<cut];after=[v for v in gold if v[0]>=cut]
    local=sorted((t,k) for t,k in win[rid] if t<cut)
    for cond in plan['conditions'][1:]:
     key=f'{rid}|{cut}|{cond}'
     if key in done:continue
     changed=True
     if cond=='C1':ids=own;ev=oe
     elif cond=='C2':ev=before;ids=encode(b.tokenizer,reference_text(ev)) if ev else []
     elif cond=='C8':ev=local;ids=encode(b.tokenizer,reference_text(ev)) if ev else []
     else:
      ev,changed=corrupt(before,cut,cond);ids=encode(b.tokenizer,reference_text(ev)) if ev else []
     result=measure_full(b,x,m,p,after,ids)
     replay=None
     if cond=='C1':
      n=min(32,len(c0)-len(own),len(result['generation']['ids']))
      replay=dict(n=n,equal=c0[len(own):len(own)+n]==result['generation']['ids'][:n])
     append(path,dict(key=key,config=source,id=rid,cut=cut,condition=cond,changed=changed,
      prefix_ids=ids,prefix_events=ev,replay=replay,**result));done.add(key);print(key,flush=True)
if __name__=='__main__':main()
