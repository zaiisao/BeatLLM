"""Fresh path A: re-encode each physical five-second window independently."""
import sys,os,json,hashlib,time
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from windows import music
from score import parse
from segments import crop,windows,with_music,CKPT,UP
from beatllm.encoders.explore_this import ExploreThisEncoder
from timing import OUT,OLD
from provenance import sha
CONFIG=hashlib.sha256(b'v1:A:local-reencode:5s:overlap1:batch4:O2-250').hexdigest()
def main():
    assert sha(CKPT)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
    path=OUT/'local_fresh.jsonl';old=read(path) if path.exists() else []
    assert all(r['config']==CONFIG for r in old)
    done={(r['id'],r['window']) for r in old};assert len(done)==len(old)
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    enc=ExploreThisEncoder(CKPT,'cuda:0','v2',UP)
    with torch.inference_mode(),path.open('a') as out:
      for r in sorted(read(OLD/'manifest.jsonl'),key=lambda r:{30:0,20:1,10:2,5:3}[r['duration_s']]):
       d=r['duration_s']
       if d==5:continue
       todo=[(i,*w) for i,w in enumerate(windows(d)) if (r['id'],i) not in done]
       if not todo:continue
       z=r['rows']['joint_list'];start=int(z['start_frame']);t=time.perf_counter()
       for j in range(0,len(todo),4):
        chunk=todo[j:j+4];inputs=[]
        for i,s,e,lo,hi in chunk:
            spec=crop(z,start+round(s*50),round((e-s)*50))
            f=enc.extract(torch.from_numpy(spec).to('cuda:0'),50)
            inputs.append(with_music(b,music(model,b,cfg,f),z['question']))
        preds=batch(b,inputs,512)
        for (i,s,e,lo,hi),p in zip(chunk,preds):
            ev,_=parse(p['text'],e-s,'joint_list',p['eos'])
            out.write(json.dumps(dict(id=r['id'],window=i,start=s,end=e,owned=[lo,hi],
                events=[(v+s,k) for v,k in ev if lo<=v+s<hi],config=CONFIG,**p))+'\n')
        out.flush();os.fsync(out.fileno())
       print(d,r['id'],round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':main()
