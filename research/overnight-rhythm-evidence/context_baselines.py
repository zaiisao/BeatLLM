"""Fresh 5s and 30s controls using the historical batch grouping."""
import sys,json,hashlib,os,time
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from timing import OUT,OLD
CONFIG=hashlib.sha256(b'v1:fresh-original:5s-batch8-512:30s-batch4-1200:O2-250').hexdigest()
def main():
    rows=read(OLD/'manifest.jsonl');path=OUT/'context_baselines.jsonl'
    old=read(path) if path.exists() else []
    assert all(r['config']==CONFIG for r in old)
    done={r['id'] for r in old};assert len(done)==len(old)
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    with torch.inference_mode(),path.open('a') as f:
        for d,n,limit in [(30,4,1200),(5,8,512)]:
            group=[r for r in rows if r['duration_s']==d]
            for i in range(0,len(group),n):
                chunk=group[i:i+n]
                # Recompute the complete original batch when resuming.
                if all(r['id'] in done for r in chunk):continue
                t=time.perf_counter()
                ins=[make_input(model,b,cfg,r['rows']['joint_list']) for r in chunk]
                preds=batch(b,ins,limit)
                for r,p in zip(chunk,preds):
                    if r['id'] in done:continue
                    f.write(json.dumps(dict(id=r['id'],duration_s=d,config=CONFIG,**p))+'\n')
                f.flush();os.fsync(f.fileno())
                print(d,i,len(group),round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':main()
