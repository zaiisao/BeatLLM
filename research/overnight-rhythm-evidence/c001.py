"""Frozen C_001 update-500 beat timing control on the same native skeleton."""
import sys,os,json,hashlib,time
from pathlib import Path
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from timing import *
from provenance import sha
from windows import sliced
from scripts.eval_sis_arm import load_feature_cache
from beatllm.conventional import C001TemporalDecoder
import torch,numpy as np
CK=Path('/disk3/jaehoon/BeatLLM-production/runs/finalization/recovered_fatcat/c001_dev/checkpoint-0500.pt')
EXPECTED='9a550b325b373f8bc8ccc6cf6fd2305a5ba30b4c56f49471f55845ea18e011e4'
def main():
    assert sha(CK)==EXPECTED
    torch.set_num_threads(2);m=C001TemporalDecoder().eval().requires_grad_(False)
    ck=torch.load(CK,map_location='cpu',weights_only=False);assert ck['update']==500
    m.load_state_dict(ck['model']);del ck
    out=OUT/'c001_peaks.jsonl';old=read(out) if out.exists() else [];done={r['id'] for r in old}
    assert len(done)==len(old) and all(r['sha256']==EXPECTED for r in old)
    with torch.inference_mode(),out.open('a') as f:
      for r in read(OLD/'manifest.jsonl'):
        if r['duration_s']!=30 or r['id'] in done:continue
        feat=load_feature_cache(r['rows']['joint_list']['feature_cache'])
        peaks=[]
        for a,b,lo,hi in windows(30):
            # C_001 requires exactly 250 frames. Shift the short final input
            # left to preserve a full 5s context, retaining original ownership.
            start=min(a,25);end=start+5;v=sliced(feat,start,end)
            vals=[];ts=[]
            for name in ('transformer','grid','subgrid'):
                s=v.streams[name];vals.append(s.values);ts.append(s.times_s)
            if any(x.shape[1]==0 for x in vals):raise RuntimeError('empty C001 stream')
            with torch.no_grad():logits=m(*vals,*ts)[0].numpy()
            for j,x in enumerate(logits):
                t=start+j/50
                if lo<=t<hi:peaks.append([round(t*50),float(x)])
        assert len(peaks)==1500 and len({a for a,b in peaks})==1500
        # All frame logits, not just decoded peaks, remain outside Git.
        # Retain only local maxima for the preregistered 50ms timing control.
        from scipy.signal import find_peaks
        v=np.array([x[1] for x in peaks]);ix=find_peaks(v)[0]
        ix=np.r_[0,ix,len(v)-1];p=[[peaks[i][0],float(v[i])] for i in sorted(set(ix))]
        f.write(json.dumps(dict(id=r['id'],sha256=EXPECTED,peaks=p))+'\n');f.flush();os.fsync(f.fileno())
        print(r['id'],flush=True)
    dump(OUT/'c001_provenance.json',dict(checkpoint_sha256=EXPECTED,update=500,
       training='Historical C_001 proposal: fold 1–7 training, fold 0 dev selection; pinned schedule SHA256 e726ffad89f2ef564380eaad22eaad4457dd86ff42b5966f76cb0fca6023db82',
       input='Full-context ET features sliced into 5s; final window left-shifted to 25s for fixed 250-frame interface; original ownership retained.',
       declared_proposal_sha256='1adae962db639dda099762c62511a18752936ec7304740aecc82cabfddb3a7ee',
       run_config_preflight={'training_rows':1000,'unique_training_recordings':550,'development_rows':170,
         'training_corpus_exposure':{'asap':250,'ballroom':250,'candombe':250,'guitarset':250}},
       provenance_scope='Run configuration and C_001 proposal declare folds 1–7 training, fold 0 development. The original schedule was unavailable for independent row-level rechecking.',
       limitation='Historical selection used development. Original training schedule not locally recovered for row-level recheck. Beat-only CNN; native labels retained for downbeat timing.'))
if __name__=='__main__':main()
