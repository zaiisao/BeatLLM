"""Dense timing signals on exactly the locally re-encoded O2 windows."""
import sys,os,json,hashlib,argparse
from pathlib import Path
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from dense_candidates import *
from segments import crop,CKPT,UP,windows
from windows import sliced
from beatllm.encoders.explore_this import ExploreThisEncoder
from beatllm.conventional import C001TemporalDecoder
from c001 import CK,EXPECTED
import torch
def main(unmasked=False):
    assert sha(CKPT)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
    assert sha(CK)==EXPECTED
    torch.set_num_threads(2)
    ck=torch.load(CK,map_location='cpu',weights_only=False)
    cnn=C001TemporalDecoder().eval().requires_grad_(False);cnn.load_state_dict(ck['model']);del ck
    enc=ExploreThisEncoder(CKPT,'cuda:0','v2',UP);sk=skeletons()
    out=OUT/('local_dense.jsonl' if unmasked else 'local_dense_v2.jsonl');old=read(out) if out.exists() else []
    config='v1-local-et-c001-50ms' if unmasked else 'v2-local-et-c001-valid-50ms'
    assert all(r['config']==config for r in old)
    done={r['id'] for r in old};assert len(done)==len(old)
    with torch.inference_mode(),out.open('a') as f:
     for r in read(OLD/'manifest.jsonl'):
      if r['duration_s']!=30 or r['id'] in done:continue
      row=r['rows']['joint_list'];start=int(row['start_frame'])
      grid=np.zeros(1500);pb=np.zeros(1500);pd=np.zeros(1500);mask=np.zeros(1500,dtype=bool);cx=np.zeros(1500)
      for a,b,lo,hi in windows(30):
        spec=crop(row,start+round(a*50),round((b-a)*50))
        z=enc.model(torch.from_numpy(spec)[None].to('cuda:0'))
        sub=enc.model.subgrid_processor;pro=z.subgrid_features.softmax(-1)
        vals=[z.grid_activations[0].cpu().numpy(),(pro*sub.is_beat).sum(-1)[0].cpu().numpy(),
          (pro*sub.is_downbeat).sum(-1)[0].cpu().numpy(),z.grid_mask[0].cpu().numpy()]
        for j in range(len(vals[0])):
          t=a+j/50
          if lo<=t<hi:
            k=round(t*50);grid[k],pb[k],pd[k],mask[k]=[v[j] for v in vals]
        # Decoder has a fixed 250-frame interface, so only its final input is shifted left.
        cs=min(a,25);spec2=crop(row,start+round(cs*50),250)
        feat=enc.extract(torch.from_numpy(spec2).to('cuda:0'),50)
        if not unmasked:feat=sliced(feat,0,5)
        ss=[feat.streams[n] for n in ('transformer','grid','subgrid')]
        ss=[type(s)(s.values.cpu(),s.times_s.cpu(),s.valid.cpu() if s.valid is not None else None,s.name,s.metadata) for s in ss]
        logits=cnn(*[s.values for s in ss],*[s.times_s for s in ss])[0].numpy()
        for j,v in enumerate(logits):
          t=cs+j/50
          if lo<=t<hi:cx[round(t*50)]=v
      ts=np.arange(1500)/50
      sig={'local_grid':({'B':grid,'DB':grid},None),'local_subgrid_offsupport':({'B':pb,'DB':pd},None),
           'local_subgrid_supported':({'B':pb,'DB':pd},mask),'local_c001':({'B':cx,'DB':cx},None)}
      vals={s:{n:select(ev,ts,v,m) for n,(v,m) in sig.items()} for s,ev in sk[r['id']].items()}
      f.write(json.dumps(dict(id=r['id'],config=config,events=vals))+'\n');f.flush();os.fsync(f.fileno())
      print(r['id'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unmasked',action='store_true');main(p.parse_args().unmasked)
