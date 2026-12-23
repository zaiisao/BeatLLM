import dataclasses
import torch
from beatllm.encoders.base import FeatureStream
def sliced(f,start,end):
    streams={}
    for name,s in f.streams.items():
        t=s.times_s if s.times_s.ndim==2 else s.times_s[None]
        valid=s.valid if s.valid is not None else torch.ones_like(t,dtype=torch.bool)
        take=valid[0] & (t[0]>=start-1e-6) & (t[0]<end-1e-6)
        streams[name]=FeatureStream(s.values[:,take],(t[:,take]-start).clamp_min(0),
            torch.ones((1,int(take.sum())),device=t.device,dtype=torch.bool),name,s.metadata)
    out=dataclasses.replace(f,streams=streams,duration_s=end-start,excerpt_start_s=f.excerpt_start_s+start)
    out.validate();return out
