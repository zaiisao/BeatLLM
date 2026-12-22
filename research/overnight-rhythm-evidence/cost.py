"""Small end-to-end wall/VRAM measurements, starting from saved spectrograms."""
import sys,time,hashlib,os
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from windows import sliced,music
from segments import crop,windows,with_music,CKPT,UP
from timing import OUT,OLD,dump,lines,parse
from beatllm.encoders.explore_this import ExploreThisEncoder
from provenance import sha
def main():
    rows=[r for r in read(OLD/'manifest.jsonl') if r['duration_s']==30]
    rows=sorted(rows,key=lambda r:hashlib.sha256(('cost|'+r['id']).encode()).hexdigest())[:2]
    assert sha(CKPT)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    enc=ExploreThisEncoder(CKPT,'cuda:0','v2',UP)
    results=[]
    with torch.inference_mode():
      for row in rows:
       z=row['rows']['joint_list'];start=int(z['start_frame'])
       for method in ('D_full','A_local','B_local_adapter','C_full_adapter','B_standalone'):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();resident=torch.cuda.memory_allocated();begin=time.perf_counter()
        spec=crop(z,start,1500);ws=windows(30);inputs=[];tasks=[]
        if method=='A_local':
            for i,(s,e,lo,hi) in enumerate(ws):
                f=enc.extract(torch.from_numpy(spec[round(s*50):round(e*50)]).to('cuda:0'),50)
                inputs.append(with_music(b,music(model,b,cfg,f),z['question']));tasks.append(('joint_list',s,e,lo,hi))
        else:
            f=enc.extract(torch.from_numpy(spec).to('cuda:0'),50)
            if method=='D_full':
                inputs=[with_music(b,music(model,b,cfg,f),z['question'])];tasks=[('joint_list',0,30,0,30)]
            elif method=='C_full_adapter':
                fl,ft,al,at=model.adapter_inputs(f)
                for s,e,lo,hi in ws:
                    fm=(ft>=s)&(ft<e);am=(at>=s)&(at<e)
                    m=interleave_explicit_anchors(fl[fm],ft[fm]-s,al[am],at[am]-s,b.tokenizer,b.embedding_layer,cfg)
                    inputs.append(with_music(b,m,z['question']));tasks.append(('joint_list',s,e,lo,hi))
            else:
                for s,e,lo,hi in ws:
                    m=music(model,b,cfg,sliced(f,s,e))
                    for task in (('beat_list','downbeat_list') if method=='B_standalone' else ('joint_list',)):
                        inputs.append(with_music(b,m,row['rows'][task]['question']));tasks.append((task,s,e,lo,hi))
        prep=time.perf_counter()-begin;tokens=0;outtokens=0;events=[]
        for j in range(0,len(inputs),4):
            preds=batch(b,inputs[j:j+4],1200 if method=='D_full' else 512)
            for p,(task,s,e,lo,hi) in zip(preds,tasks[j:j+4]):
                tokens+=p['input_tokens'];outtokens+=p['generated_tokens']
                ev,_=parse(p['text'],e-s,task,p['eos'])
                events.extend((t+s,k) for t,k in ev if lo<=t+s<hi)
        events.sort();torch.cuda.synchronize()
        results.append(dict(id=row['id'],method=method,wall_s=time.perf_counter()-begin,
          preprocessing_adapter_prompt_s=prep,input_tokens=tokens,output_tokens=outtokens,
          resident_allocated_bytes=resident,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_increment_bytes=torch.cuda.max_memory_allocated()-resident,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
          generations=len(inputs),merged_events=len(events)))
        dump(OUT/'cost.json',results);print(row['id'],method,results[-1]['wall_s'],flush=True)
       from timing import native_events,retime
       for method in ('native_viterbi','native_plus_local_o2'):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();resident=torch.cuda.memory_allocated();begin=time.perf_counter()
        spec=crop(z,start,1500)
        enc.model.subgrid_processor.mask_method='viterbi'
        enc.model.subgrid_processor.viterbi_transition_prob=.3
        out=enc.model(torch.from_numpy(spec)[None].to('cuda:0'))
        nat={k:torch.nonzero(v[0],as_tuple=False).flatten().cpu().tolist()
             for k,v in [('beat_frames',out.beat_mask),('downbeat_frames',out.downbeat_mask)]}
        s=native_events(nat);tokens=outtokens=0
        if method=='native_plus_local_o2':
            inputs=[];tasks=[]
            for a0,b0,lo,hi in windows(30):
                f=enc.extract(torch.from_numpy(spec[round(a0*50):round(b0*50)]).to('cuda:0'),50)
                inputs.append(with_music(b,music(model,b,cfg,f),z['question']));tasks.append((a0,b0,lo,hi))
            local=[]
            for j in range(0,len(inputs),4):
                for p,(a0,b0,lo,hi) in zip(batch(b,inputs[j:j+4],512),tasks[j:j+4]):
                    tokens+=p['input_tokens'];outtokens+=p['generated_tokens']
                    ev,_=parse(p['text'],b0-a0,'joint_list',p['eos'])
                    local.extend((t+a0,k) for t,k in ev if lo<=t+a0<hi)
            s=retime(s,sorted(local))[0]
        torch.cuda.synchronize()
        results.append(dict(id=row['id'],method=method,wall_s=time.perf_counter()-begin,input_tokens=tokens,
          output_tokens=outtokens,resident_allocated_bytes=resident,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
          peak_increment_bytes=torch.cuda.max_memory_allocated()-resident,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
          generations=0 if method=='native_viterbi' else len(windows(30)),merged_events=len(s)))
        dump(OUT/'cost.json',results);print(row['id'],method,results[-1]['wall_s'],flush=True)
if __name__=='__main__':main()
