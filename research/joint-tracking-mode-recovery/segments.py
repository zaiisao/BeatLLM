"""Conditional five-second segmentation with one-second overlap. Frozen inference only."""
import sys,json,math,argparse,zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'retrieval-optimization-interference-audit'))
from common import setup,restore,torch,sha
from data import *
from infer import musical,batch,compose_question_embeddings,interleave_explicit_anchors
from score import parse
from beatllm.encoders.explore_this import ExploreThisEncoder
CKPT=Path('/disk3/jaehoon/BeatLLM-migration/artifacts/explore_this_author_fold0_v2/author_fold0.ckpt')
UP=Path('/disk3/jaehoon/BeatLLM-migration/checkout/external/explore-this')
def crop(r,start,n):
    path=Path(r['spectrogram_archive']);member=r['spectrogram_key']
    if path.suffix=='.npy':return np.asarray(np.load(path,mmap_mode='r')[start:start+n],dtype=np.float32)
    with zipfile.ZipFile(path) as z:
        info=z.getinfo(member)
        with z.open(info) as f:
            ver=np.lib.format.read_magic(f)
            shape,fortran,dtype=(np.lib.format.read_array_header_1_0(f) if ver==(1,0) else np.lib.format.read_array_header_2_0(f))
            assert shape[1]==128 and not fortran
            off=f.tell()
            if info.compress_type==zipfile.ZIP_STORED:
                f.seek(off+start*128*dtype.itemsize);v=np.frombuffer(f.read(n*128*dtype.itemsize),dtype=dtype).reshape(-1,128).copy()
            else:
                f.seek(0);v=np.lib.format.read_array(f,allow_pickle=False)[start:start+n]
    assert v.shape==(n,128)
    return v.astype(np.float32,copy=False)
def windows(d):
    starts=[0]
    while starts[-1]+5<d:starts.append(starts[-1]+4)
    ends=[min(d,s+5) for s in starts]
    bounds=[0]+[(ends[i]+starts[i+1])/2 for i in range(len(starts)-1)]+[d]
    return [(s,e,bounds[i],bounds[i+1]) for i,(s,e) in enumerate(zip(starts,ends))]
def with_music(b,m,q):
    ids=b.chat_ids([{'role':'user','content':q}],enable_thinking=False,add_generation_prompt=True)
    return compose_question_embeddings(m,ids,b.embedding_layer)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['full','local'],required=True);args=ap.parse_args()
    assert sha(CKPT)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
    rows=read(OUT/'manifest.jsonl');model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    encoder=ExploreThisEncoder(CKPT,'cuda:0','v2',UP) if args.mode=='local' else None
    path=OUT/f'segments_{args.mode}.jsonl';done={(r['id'],r['window']) for r in read(path)} if path.exists() else set()
    with torch.inference_mode(),path.open('a') as f:
        for e in rows:
            d=e['duration_s'];r=e['rows']['joint_list']
            if d==5:continue
            ws=windows(d)
            if all((e['id'],i) in done for i in range(len(ws))):continue
            fullmusic=musical(model,b,cfg,r) if args.mode=='full' else None
            pending=[(i,*w) for i,w in enumerate(ws) if (e['id'],i) not in done]
            batch_size=2 if args.mode=='full' and d>=20 else 4
            for at in range(0,len(pending),batch_size):
                chunk=pending[at:at+batch_size];inputs=[]
                for i,start,end,lo,hi in chunk:
                    if args.mode=='full':
                        q=r['question']+f' Only return events from {lo:.2f} to {hi:.2f} seconds, using timestamps relative to the full excerpt start.'
                        inp=with_music(b,fullmusic,q)
                    else:
                        spec=crop(r,int(r['start_frame'])+round(start*50),round((end-start)*50))
                        feat=encoder.extract(torch.from_numpy(spec).to('cuda:0'),50)
                        fl,ft,al,atime=model.adapter_inputs(feat)
                        m=interleave_explicit_anchors(fl,ft,al,atime,b.tokenizer,b.embedding_layer,cfg)
                        inp=with_music(b,m,r['question'])
                    inputs.append(inp)
                outputs=batch(b,inputs,512)
                for (i,start,end,lo,hi),p in zip(chunk,outputs):
                    ev,_=parse(p['text'],end if args.mode=='full' else end-start,'joint_list',p['eos'])
                    if args.mode=='local':ev=[(t+start,k) for t,k in ev]
                    kept=[(t,k) for t,k in ev if lo<=t<hi]
                    f.write(json.dumps({'id':e['id'],'window':i,'start':start,'end':end,'owned':[lo,hi],
                        'events':kept,**p})+'\n');f.flush()
                del inputs,outputs
            if len(done)%100==0:print(args.mode,e['id'],flush=True)
if __name__=='__main__':main()
