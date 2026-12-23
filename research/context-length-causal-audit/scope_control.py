"""Isolate the interval instruction from the original question wording."""
from run import *
SUFFIX=' Only return events from 0.00 to 5.00 seconds, using timestamps relative to the excerpt start.'
def main():
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 path=D/'scope_raw.jsonl';source=hashlib.sha256((config()+sha(Path(__file__))+sha(Path(__file__).with_name('run.py'))+sha(Path(__file__).with_name('core.py'))).encode()).hexdigest()
 old=read(path) if path.exists() else [];assert all(r['config']==source for r in old)
 done={r['key'] for r in old};assert len(done)==len(old)
 with torch.inference_mode():
  for rid in SMOKE:
   f=load_feature_cache(BY[rid]['cache'],device='cuda:0')
   fl,ft,al,at=model.adapter_inputs(f)
   full=interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)
   local,_=l.block(proj(rid)['local'][0],0)
   for cond in ('S1','S2','S3'):
    key=f'{rid}|{cond}'
    if key in done:continue
    music=local if cond=='S1' else full
    q,ids=l.question(QUEST['joint_list']+(SUFFIX if cond in ('S1','S2') else ''))
    x=torch.cat((music.to(q.dtype),q),1);m=torch.ones(x.shape[:2],device=x.device,dtype=torch.long);p=positions(m)
    result,_=measure(b,x,m,p,music.shape[1]-1,target(rid,0),'joint_list',gen=False)
    torch.cuda.synchronize();t=time.perf_counter()
    result['generation']=generate_cached(b,x,m,p,512 if cond=='S1' else 1200)
    torch.cuda.synchronize()
    append(path,dict(key=key,config=source,id=rid,condition=cond,task='joint_list',block=0,
     question_sha=digest_tensor(ids),music_sha=digest_tensor(music),generation_s=time.perf_counter()-t,**result))
    print(key,flush=True)
if __name__=='__main__':main()
