"""Bounded end-to-end cost from stored spectrograms through frozen generation."""
from run import *
from segments import crop,CKPT,UP
from beatllm.encoders.explore_this import ExploreThisEncoder
def main():
 from common import sha as checksha,O2,EXPECTED
 assert checksha(O2)==EXPECTED
 assert checksha(CKPT)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
 selected=sorted(SMOKE,key=lambda s:hashlib.sha256(('cost|'+s).encode()).hexdigest())[:3]
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 enc=ExploreThisEncoder(CKPT,'cuda:0','v2',UP)
 man={r['id']:r for r in read(OLD/'manifest.jsonl')}
 out=[]
 with torch.inference_mode():
  for rid in selected:
   row=man[rid]['rows']['joint_list'];z=proj(rid)
   for cond in ('B4','D0','D1','B6'):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    spec=crop(row,int(row['start_frame']),1500)
    f=enc.extract(torch.from_numpy(spec).to('cuda:0'),50)
    if cond=='B4':
     ps=[pack(model.adapter_inputs(sliced(f,5*j,5*j+5))) for j in range(6)]
     blocks=[l.block(p,j) for j,p in enumerate(ps)];q,_=l.question(question(0,5));x=l.combine(blocks,q)
    elif cond=='B6':
     p=pack(model.adapter_inputs(sliced(f,0,5)));q,_=l.question(question(0,5));x=l.combine([l.block(p,0)],q)
    else:
     p=model.adapter_inputs(f if cond=='D1' else sliced(f,0,5))
     if cond=='D1':p=cutproj(p,0,5)
     q,_=l.question(QUEST['joint_list']);x=l.combine([l.block(pack(p),0)],q)
    torch.cuda.synchronize();prep=time.perf_counter()-start
    m=torch.ones(x.shape[:2],device=x.device,dtype=torch.long)
    g=generate_cached(b,x,m,positions(m),512)
    torch.cuda.synchronize()
    out.append(dict(id=rid,condition=cond,wall_s=time.perf_counter()-start,preprocessing_s=prep,
      input_tokens=x.shape[1],output_tokens=len(g['ids']),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
      eos=g['eos']))
    write(D/'cost.json',out);print(rid,cond,out[-1]['wall_s'],flush=True)
if __name__=='__main__':main()
