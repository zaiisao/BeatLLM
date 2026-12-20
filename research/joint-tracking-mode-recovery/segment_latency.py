"""Measure complete cached-input segment inference on one fixed long example."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'retrieval-optimization-interference-audit'))
from common import setup,restore,torch
from data import *
from infer import musical,batch,interleave_explicit_anchors
from segments import windows,crop,with_music,CKPT,UP,ExploreThisEncoder,np
def main():
    e=next(r for r in read(OUT/'manifest.jsonl') if r['duration_s']==30);r=e['rows']['joint_list']
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    enc=ExploreThisEncoder(CKPT,'cuda:0','v2',UP);out=[]
    with torch.inference_mode():
        for mode in ('full','local'):
            torch.cuda.synchronize();start=time.perf_counter();tin=tout=0
            full=musical(model,b,cfg,r) if mode=='full' else None
            for loff,end,lo,hi in windows(30):
                if mode=='full':
                    inp=with_music(b,full,r['question']+f' Only return events from {lo:.2f} to {hi:.2f} seconds, using timestamps relative to the full excerpt start.')
                else:
                    spec=crop(r,int(r['start_frame'])+round(loff*50),round((end-loff)*50))
                    feat=enc.extract(torch.from_numpy(spec).to('cuda:0'),50)
                    fl,ft,al,at=model.adapter_inputs(feat)
                    inp=with_music(b,interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg),r['question'])
                p=batch(b,[inp],512)[0];tin+=p['input_tokens'];tout+=p['generated_tokens']
            torch.cuda.synchronize()
            out.append({'id':e['id'],'mode':mode,'wall_s':time.perf_counter()-start,'input_tokens_sum':tin,'output_tokens_sum':tout})
    (OUT/'segment_latency.json').write_text(json.dumps({'scope':'Single fixed 30s example, model loaded. Includes cached input loading, adapter, generation and local Explore This encoding. Sequential windows.','rows':out},indent=2)+'\n')
if __name__=='__main__':main()
