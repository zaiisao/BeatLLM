"""Five-second B identity at the adapter input/output, without a Qwen forward."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from common import FullResolutionRhythmAdapter,load_checkpoint,O2,EXPECTED,sha,torch
from scripts.eval_sis_arm import load_feature_cache
from windows import sliced
from timing import OUT,OLD,read,lines,dump
def main():
    assert sha(O2)==EXPECTED
    torch.set_num_threads(2)
    ad=FullResolutionRhythmAdapter(llm_dim=4096).eval().requires_grad_(False)
    load_checkpoint(O2,adapter=ad,mode='weights_only',strict=True,map_location='cpu')
    out=[]
    with torch.inference_mode():
      for r in read(OLD/'manifest.jsonl'):
        if r['duration_s']!=5:continue
        f=load_feature_cache(r['rows']['joint_list']['feature_cache'],device='cpu');sf=sliced(f,0,5)
        def run(f):
            ss=[f.streams[n] for n in ('transformer','grid','subgrid')]
            vals=[];ts=[]
            for s in ss:
                mask=s.valid[0] if s.valid is not None else torch.ones(s.values.shape[1],dtype=torch.bool)
                vals.append(s.values[:,mask].float());ts.append(s.times_s[:,mask].float())
            z=ad(*vals,*ts,subgrid_mask=torch.ones_like(ts[2],dtype=torch.bool))[0]
            return vals,ts,z
        v,t,z=run(f);vv,tt,zz=run(sf)
        same=all(torch.equal(a,b) for a,b in zip(v+ t,vv+tt))
        out.append(dict(id=r['id'],input_equal=same,output_equal=bool(torch.equal(z,zz)),
          output_max_abs=float((z-zz).abs().max()),stream_counts=[x.shape[1] for x in v],
          sliced_counts=[x.shape[1] for x in vv]))
    lines(OUT/'identity_recordings.jsonl',out)
    dump(OUT/'identity_summary.json',dict(n=len(out),identical_inputs=sum(r['input_equal'] for r in out),
       identical_outputs=sum(r['output_equal'] for r in out),max_abs=max(r['output_max_abs'] for r in out),
       note='CPU frozen adapter only; identical embeddings and prompt construction imply the same 5s path. No independent generation.'))
if __name__=='__main__':main()
