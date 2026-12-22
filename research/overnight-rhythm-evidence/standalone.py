"""Matched standalone beat/downbeat generations for the 30s candidate."""
import sys,json,os,hashlib,time,collections,argparse
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from windows import sliced,music
from segments import windows,with_music
from timing import OUT,OLD
CONFIG=hashlib.sha256(b'v1:O2:30s:full-or-B:5s-overlap1:standalone:greedy').hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['full','B'],required=True);mode=p.parse_args().mode
    rows=[r for r in read(OLD/'manifest.jsonl') if r['duration_s']==30]
    path=OUT/f'standalone_{mode}.jsonl';old=read(path) if path.exists() else []
    assert all(r['config']==CONFIG for r in old)
    done={(r['id'],r['task'],r['window']) for r in old};assert len(done)==len(old)
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    with torch.inference_mode(),path.open('a') as out:
      if mode=='full':
       for task in ('beat_list','downbeat_list'):
        for j in range(0,len(rows),4):
            group=rows[j:j+4]
            if all((r['id'],task,0) in done for r in group):continue
            inputs=[make_input(model,b,cfg,r['rows'][task]) for r in group]
            preds=batch(b,inputs,1200)
            for r,z in zip(group,preds):
                if (r['id'],task,0) not in done:
                    out.write(json.dumps(dict(id=r['id'],task=task,window=0,config=CONFIG,**z))+'\n')
            out.flush();os.fsync(out.fileno());print(mode,task,j,flush=True)
      else:
       for r in rows:
        todo=[(i,*w) for i,w in enumerate(windows(30)) if any((r['id'],task,i) not in done for task in ('beat_list','downbeat_list'))]
        if not todo:continue
        f=load_feature_cache(r['rows']['joint_list']['feature_cache'],device='cuda:0')
        ms=[music(model,b,cfg,sliced(f,start,end)) for i,start,end,lo,hi in todo]
        for task in ('beat_list','downbeat_list'):
            for j in range(0,len(todo),4):
                chunk=todo[j:j+4];inputs=[with_music(b,m,r['rows'][task]['question']) for m in ms[j:j+4]]
                preds=batch(b,inputs,512)
                for (i,start,end,lo,hi),z in zip(chunk,preds):
                    if (r['id'],task,i) in done:continue
                    ev,_=parse_standalone(z,end-start,task)
                    events=[(t+start,k) for t,k in ev if lo<=t+start<hi]
                    out.write(json.dumps(dict(id=r['id'],task=task,window=i,start=start,end=end,
                        owned=[lo,hi],events=events,config=CONFIG,**z))+'\n')
                out.flush();os.fsync(out.fileno())
        print(mode,r['id'],flush=True)
def parse_standalone(z,d,task):
    from score import parse
    return parse(z['text'],d,task,z['eos'])
if __name__=='__main__':main()
