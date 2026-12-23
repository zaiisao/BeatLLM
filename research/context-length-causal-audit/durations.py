"""Length controls with a fixed 30s ET target and 10/20s visible context."""
from run import *
def main():
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 path=D/'duration_raw.jsonl';source=hashlib.sha256((config()+sha(D/'donors.json')+sha(Path(__file__))+sha(Path(__file__).with_name('run.py'))+sha(Path(__file__).with_name('core.py'))).encode()).hexdigest()
 old=read(path) if path.exists() else [];assert all(r['config']==source for r in old)
 done={r['key'] for r in old};assert len(done)==len(old)
 with torch.inference_mode():
  for rid in BY:
   for dur in (10,20):
    for cond in ('B4','B3'):
     key=f'{rid}|{dur}|{cond}'
     if key in done:continue
     blocks,_=bblocks(l,rid,0,cond);blocks=blocks[:dur//5]
     q,ids=l.question(question(0,5));x=l.combine(blocks,q)
     mask=torch.ones(x.shape[:2],device=x.device,dtype=torch.long);pos=positions(mask)
     result,_=measure(b,x,mask,pos,blocks[0][0].shape[1]-1,target(rid,0),'joint_list')
     append(path,dict(key=key,config=source,id=rid,duration=dur,condition=cond,**result))
     done.add(key);print(key,flush=True)
if __name__=='__main__':main()
