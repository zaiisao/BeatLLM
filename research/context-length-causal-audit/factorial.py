"""Small 2x2x2 interaction test with the target and question held fixed."""
from history import *
def main():
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 path=D/'factorial_raw.jsonl';source=hashlib.sha256((config()+sha(Path(__file__))+sha(Path(__file__).with_name('history.py'))+sha(Path(__file__).with_name('run.py'))+sha(Path(__file__).with_name('core.py'))).encode()).hexdigest()
 old=read(path) if path.exists() else [];assert all(r['config']==source for r in old)
 done={r['key'] for r in old};assert len(done)==len(old)
 with torch.inference_mode():
  for rid in SMOKE:
   gold=target(rid,0);cut=2.5;before=[v for v in gold if v[0]<cut];after=[v for v in gold if v[0]>=cut]
   for adapter in ('local','global'):
    for scope in ('short','long'):
     blocks,_=bblocks(l,rid,0,'B4' if scope=='long' else 'B6')
     blocks[0]=l.block(proj(rid)['local' if adapter=='local' else 'globalp'][0],0)
     q,_=l.question(question(0,5));x=l.combine(blocks,q)
     m=torch.ones(x.shape[:2],device=x.device,dtype=torch.long);p=positions(m);end=blocks[0][0].shape[1]-1
     natural_key=f'{rid}|{adapter}|{scope}|natural'
     if natural_key in done:
      prev=next(r for r in read(path) if r['key']==natural_key);natural=prev['natural_prefix']
     else:
      g=generate_cached(b,x,m,p,512);natural,_=completed(b.tokenizer,g['ids'],cut)
      result,_=measure(b,x,m,p,end,after,'joint_list',prefix=natural)
      append(path,dict(key=natural_key,config=source,id=rid,adapter=adapter,scope=scope,history='natural',natural_prefix=natural,initial_generation=g,**result));done.add(natural_key)
     key=f'{rid}|{adapter}|{scope}|correct'
     if key not in done:
      ids=encode(b.tokenizer,reference_text(before)) if before else []
      result,_=measure(b,x,m,p,end,after,'joint_list',prefix=ids)
      append(path,dict(key=key,config=source,id=rid,adapter=adapter,scope=scope,history='correct',**result));done.add(key)
     print(rid,adapter,scope,flush=True)
if __name__=='__main__':main()
