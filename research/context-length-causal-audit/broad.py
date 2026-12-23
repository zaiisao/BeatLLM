from run import *
def main():
 plan=json.loads((D/'broad_plan.json').read_text())
 path=Path('experiments/retrieval_optimization_interference_audit/full_manifest.jsonl')
 assert sha(path)==plan['manifest_sha256']
 wanted={r['index'] for r in plan['rows']}
 rows={i:json.loads(s)['row'] for i,s in enumerate(path.open()) if i in wanted}
 # Offset fixed from projected lengths, independently of model outcomes.
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 offset=int(statistics_median([sum(250+len(proj(r['id'])['local'][j][2])+sum(l.lens[j*250:(j+1)*250]) for j in range(1,6)) for r in PANEL]))
 out=D/'broad_raw.jsonl';source=hashlib.sha256((sha(D/'broad_plan.json')+sha(Path(__file__))+sha(Path(__file__).with_name('run.py'))+sha(Path(__file__).with_name('core.py'))).encode()).hexdigest()
 old=read(out) if out.exists() else [];assert all(r['config']==source for r in old)
 done={r['key'] for r in old};assert len(done)==len(old)
 with torch.inference_mode():
  for entry in plan['rows']:
   r=rows[entry['index']];assert r['feature_cache_sha256']==entry['cache_sha256'] and sha(r['feature_cache'])==entry['cache_sha256']
   f=load_feature_cache(r['feature_cache'],device='cuda:0');p=pack(model.adapter_inputs(f))
   m,_=l.block(p,0);q,_=l.question(r['question']);x=torch.cat((m,q),1)
   db=set(r['target_downbeat_frames']);ev=[(t/50,'DB' if t in db else 'B') for t in r['target_frames']]
   base=None
   for cond in plan['conditions']:
    key=str(entry['index'])+'|'+cond
    n=x.shape[1];mn=m.shape[1];xx=x;mask=torch.ones((1,n),device=x.device,dtype=torch.long);pos=positions(mask);end=mn-1
    if cond=='A1':pos[1:]+=offset
    if cond=='A2':
     xx=torch.cat((x.new_zeros((1,offset,x.shape[-1])),x),1)
     mask=torch.cat((mask.new_zeros((1,offset)),mask),1)
     rope=torch.cat((mask.new_zeros((1,offset)),torch.arange(n,device=x.device)[None]),1)
     xx,mask,pos=make_batch(xx,rope,mask,2);end+=offset
    else:
     if cond=='A4':pos[1:,:,mn:]+=offset
     xx,mask,pos=make_batch(xx,pos[1],mask,2)
    if key in done:
     if cond=='A0':_,base=measure(b,xx,mask,pos,end,ev,'joint_list',gen=False)
     continue
    result,h=measure(b,xx,mask,pos,end,ev,'joint_list',baseline=base)
    if cond=='A0':base=h
    append(out,dict(key=key,config=source,recording_id=entry['recording_id'],corpus=entry['corpus'],condition=cond,
      reference=ev,offset=offset,**result));done.add(key);print(key,flush=True)
def statistics_median(v):
 import statistics
 return statistics.median(v)
if __name__=='__main__':main()
