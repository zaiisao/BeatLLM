"""Check physical alignment and token layouts for A/B/C/D on fixed examples."""
import sys,hashlib,os
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from windows import sliced,music
from segments import crop,CKPT,UP,with_music
from beatllm.encoders.explore_this import ExploreThisEncoder
from timing import OUT,OLD,dump
from provenance import sha
import numpy as np
def delta(x,y):
    assert x.shape==y.shape,(x.shape,y.shape)
    z=(x.float()-y.float()).abs()
    return dict(shape=list(x.shape),mae=float(z.mean()) if z.numel() else 0,max=float(z.max()) if z.numel() else 0,
                equal=bool(torch.equal(x,y)))
def layout(model,b,cfg,f):
    fl,ft,al,at=model.adapter_inputs(f)
    m=interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)
    return fl,ft,al,at,m
def main():
    rows=[r for r in read(OLD/'manifest.jsonl') if r['duration_s']==30]
    selected=sorted(rows,key=lambda r:hashlib.sha256(('audit|'+r['id']).encode()).hexdigest())[:3]
    assert sha(CKPT)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    enc=ExploreThisEncoder(CKPT,'cuda:0','v2',UP);out=[]
    with torch.inference_mode():
      for r in selected:
        row=r['rows']['joint_list'];start=int(row['start_frame'])
        spec=crop(row,start,1500);shortspec=crop(row,start,250)
        assert np.array_equal(spec[:250],shortspec)
        short=enc.extract(torch.from_numpy(shortspec).to('cuda:0'),50)
        fresh=enc.extract(torch.from_numpy(spec).to('cuda:0'),50)
        long=load_feature_cache(row['feature_cache'],device='cuda:0')
        cut=sliced(long,0,5);whole=sliced(long,0,30)
        streams={}
        for n,s in long.streams.items():
            mask=s.valid[0] if s.valid is not None else torch.ones(s.values.shape[1],device=s.values.device,dtype=torch.bool)
            assert torch.equal(whole.streams[n].values,s.values[:,mask])
            x=short.streams[n];y=cut.streams[n];z=fresh.streams[n]
            tx=x.times_s[0];ty=y.times_s[0];tz=z.times_s[0]
            mx=x.valid[0] if x.valid is not None else torch.ones_like(tx,dtype=torch.bool)
            mz=z.valid[0] if z.valid is not None else torch.ones_like(tz,dtype=torch.bool)
            tx=tx[mx];vx=x.values[:,mx];ty=ty[y.valid[0]];vy=y.values[:,y.valid[0]]
            if len(tx) and len(ty):
                nearest=(tx[:,None]-ty[None,:]).abs().argmin(1);same=(tx-ty[nearest]).abs()<1e-5
                dif=delta(vx[:,same],vy[:,nearest[same]])
            else:same=torch.zeros(len(tx),device=tx.device,dtype=torch.bool);dif=None
            streams[n]=dict(short_count=len(tx),long_open_count=len(ty),exact_time_matches=int(same.sum()),
                matched_value_difference=dif,cached_vs_fresh=(
                  delta(s.values[:,mask],z.values[:,mz]) if int(mask.sum())==int(mz.sum()) else None))
        fa,ta,aa,at,ma=layout(model,b,cfg,short)
        fb,tb,ab,bt,mb=layout(model,b,cfg,cut)
        fc,tc,ac,ct,mc=layout(model,b,cfg,long)
        fm=(tc>=0)&(tc<5);am=(ct>=0)&(ct<5)
        assert torch.equal(tb,tc[fm]) and torch.equal(bt,ct[am])
        assert torch.equal(bt,ct[am])
        mc5=interleave_explicit_anchors(fc[fm],tc[fm],ac[am],ct[am],b.tokenizer,b.embedding_layer,cfg)
        ia,ib,ic,id_= [with_music(b,m,row['question']) for m in (ma,mb,mc5,mc)]
        assert ib.shape==ic.shape
        out.append(dict(id=r['id'],physical_spectrogram_equal=True,whole_slice_identity=True,streams=streams,
          token_shapes=dict(A=list(ia.shape),B=list(ib.shape),C=list(ic.shape),D=list(id_.shape)),
          B_C_same_time_coordinates=True,B_C_same_auxiliary_coordinates=True,
          B_C_projected_difference=delta(fb,fc[fm]),A_B_frame_difference=delta(fa,fb),
          A_B_auxiliary_counts=[len(at),len(bt)],A_B_music_difference=delta(ma,mb) if ma.shape==mb.shape else None,
          B_C_music_difference=delta(mb,mc5),
          note='Same 5s prompt and construction for A/B/C. D has full music context and generation scope.'))
        print(r['id'],flush=True)
    dump(OUT/'context_audit.json',out)
if __name__=='__main__':main()
