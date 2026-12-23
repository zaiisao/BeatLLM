"""Complete free generation at the two shorter positional offsets."""
from run import *
def main():
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 path=D/'position_extra_raw.jsonl';source=hashlib.sha256((config()+sha(Path(__file__))+sha(Path(__file__).with_name('run.py'))+sha(Path(__file__).with_name('core.py'))).encode()).hexdigest()
 old=read(path) if path.exists() else [];assert all(r['config']==source for r in old)
 done={r['key'] for r in old};assert len(done)==len(old)
 with torch.inference_mode():
  for rid in SMOKE:
   for d in (10,20):
    for cond in ('A1','A2','A3','A4'):
     key=f'{rid}|{d}|{cond}'
     if key in done:continue
     x,m,p,e,meta=ainput(l,rid,cond,d)
     result,_=measure(b,x,m,p,e,local_events(rid,0),'joint_list')
     append(path,dict(key=key,config=source,id=rid,condition=cond,block=0,offset_seconds=d,task='joint_list',layout=meta,**result))
     print(key,flush=True)
if __name__=='__main__':main()
