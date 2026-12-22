"""End-to-end cost of fixed-skeleton cheap timing controls."""
import sys,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from segments import crop,windows,CKPT,UP
from windows import sliced
from timing import OUT,OLD,dump,native_events
from dense_candidates import select,sha
from c001 import CK,EXPECTED
from beatllm.encoders.explore_this import ExploreThisEncoder
from beatllm.conventional import C001TemporalDecoder
import numpy as np
def main():
    assert sha(CKPT)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
    assert sha(CK)==EXPECTED
    torch.set_num_threads(2)
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    enc=ExploreThisEncoder(CKPT,'cuda:0','v2',UP)
    c=C001TemporalDecoder().eval().requires_grad_(False)
    ck=torch.load(CK,map_location='cpu',weights_only=False);c.load_state_dict(ck['model']);del ck
    rs=sorted([r for r in read(OLD/'manifest.jsonl') if r['duration_s']==30],
        key=lambda r:hashlib.sha256(('cost|'+r['id']).encode()).hexdigest())[:2]
    out=[];ts=np.arange(1500)/50
    with torch.inference_mode():
      for r in rs:
       z=r['rows']['joint_list']
       for method in ('native_plus_local_grid','native_plus_local_c001'):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();resident=torch.cuda.memory_allocated();t=time.perf_counter()
        spec=crop(z,int(z['start_frame']),1500)
        enc.model.subgrid_processor.mask_method='viterbi';enc.model.subgrid_processor.viterbi_transition_prob=.3
        v=enc.model(torch.from_numpy(spec)[None].to('cuda:0'))
        nat={k:torch.nonzero(x[0],as_tuple=False).flatten().cpu().tolist() for k,x in [('beat_frames',v.beat_mask),('downbeat_frames',v.downbeat_mask)]}
        sk=native_events(nat);v0=np.zeros(1500)
        for s,e,lo,hi in windows(30):
          if method.endswith('grid'):
            v=enc.model(torch.from_numpy(spec[round(s*50):round(e*50)])[None].to('cuda:0'))
            values=v.grid_activations[0].cpu().numpy();start=s
          else:
            start=min(s,25);f=enc.extract(torch.from_numpy(spec[round(start*50):round((start+5)*50)]).to('cuda:0'),50)
            f=sliced(f,0,5)
            ss=[f.streams[n] for n in ('transformer','grid','subgrid')]
            values=c(*[x.values.cpu() for x in ss],*[x.times_s.cpu() for x in ss])[0].numpy()
          for j,x in enumerate(values):
            at=start+j/50
            if lo<=at<hi:v0[round(at*50)]=x
        ev=select(sk,ts,{'B':v0,'DB':v0})
        torch.cuda.synchronize()
        out.append(dict(id=r['id'],method=method,wall_s=time.perf_counter()-t,input_tokens=0,output_tokens=0,
          resident_allocated_bytes=resident,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
          peak_increment_bytes=torch.cuda.max_memory_allocated()-resident,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
          generations=0,merged_events=len(ev)))
        dump(OUT/'cost_controls.json',out);print(r['id'],method,out[-1]['wall_s'],flush=True)
if __name__=='__main__':main()
