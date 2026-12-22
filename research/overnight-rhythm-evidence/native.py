"""Re-encode only authorized development crops for native and dense controls."""
import sys,json,hashlib,time,os,collections
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from timing import *
from provenance import sha
from segments import crop,CKPT,UP
from beatllm.encoders.explore_this import ExploreThisEncoder
import torch,numpy as np
from scipy.signal import find_peaks
CONFIG=hashlib.sha256(b'v1:native-viterbi-p03:full-and-local:5s-overlap1:grid-activation-and-subgrid-premask').hexdigest()
def decode(enc,spec):
    sub=enc.model.subgrid_processor
    sub.mask_method='viterbi';sub.viterbi_transition_prob=.3
    z=enc.model(torch.from_numpy(spec).unsqueeze(0).to('cuda:0'))
    ev=lambda mask:torch.nonzero(mask[0],as_tuple=False).flatten().cpu().tolist()
    prob=z.subgrid_features.softmax(-1)
    pb=(prob*sub.is_beat).sum(-1)[0].cpu().numpy()
    pd=(prob*sub.is_downbeat).sum(-1)[0].cpu().numpy()
    mask=z.grid_mask[0].cpu().numpy().astype(bool)
    grid=z.grid_activations[0].float().cpu().numpy()
    def peaks(x,valid=None):
        idx=find_peaks(x)[0]
        if len(x)>1 and x[0]>x[1]:idx=np.r_[0,idx]
        if len(x)>1 and x[-1]>x[-2]:idx=np.r_[idx,len(x)-1]
        if valid is not None:idx=idx[valid[idx]]
        return [[int(i),float(x[i])] for i in idx]
    return dict(beat_frames=ev(z.beat_mask),downbeat_frames=ev(z.downbeat_mask),
       grid_peaks=peaks(grid),subbeat_peaks=peaks(pb),subdb_peaks=peaks(pd),
       supported_subbeat_peaks=peaks(pb,mask),supported_subdb_peaks=peaks(pd,mask),
       candidate_frames=int(mask.sum()),n_frames=len(grid))
def main():
    assert sha(CKPT)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
    enc=ExploreThisEncoder(CKPT,'cuda:0','v2',UP)
    path=OUT/'native_controls.jsonl';old=read(path) if path.exists() else []
    assert all(x['config']==CONFIG for x in old)
    done={r['id'] for r in old};assert len(done)==len(old)
    rows=[r for r in read(OLD/'manifest.jsonl') if r['duration_s']==30]
    with torch.inference_mode(),path.open('a') as f:
        for r in rows:
            if r['id'] in done:continue
            t=time.perf_counter();z=r['rows']['joint_list'];start=int(z['start_frame'])
            spec=lambda a,b:crop(z,start+round(a*50),round((b-a)*50))
            full=decode(enc,spec(0,30));local=[]
            for i,a,b,lo,hi in [(i,*v) for i,v in enumerate(windows(30))]:
                p=decode(enc,spec(a,b))
                owned=lambda xs:[int(x+round(a*50)) for x in xs if lo<=(x/50+a)<hi]
                local.append(dict(window=i,start=a,end=b,owned=[lo,hi],
                    beat_frames=owned(p['beat_frames']),downbeat_frames=owned(p['downbeat_frames'])))
            row=dict(id=r['id'],config=CONFIG,full=full,local=local,wall_s=time.perf_counter()-t)
            f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
            print(r['id'],round(row['wall_s'],2),flush=True)
if __name__=='__main__':main()
