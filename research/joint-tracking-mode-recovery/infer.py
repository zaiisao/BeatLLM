"""Frozen Qwen inference for output guidance and cached standalone controls."""
import os,sys,time,json,collections,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'retrieval-optimization-interference-audit'))
from common import setup,restore,clear_rotary_state,torch,sha
from data import OUT,read,freeze
from scripts.eval_sis_arm import load_feature_cache
from beatllm.representations.temporal import interleave_explicit_anchors,compose_question_embeddings
from beatllm.backbones.qwen import decode_generation
GUIDE="\nReturn every beat. Downbeats are a subset of beats. Label ordinary beats B and downbeats DB. Do not return only downbeats. Format example only: <seconds>: B\n<seconds>: DB. Return only the chronological event lines."
def musical(model,b,cfg,r,condition='actual',donor=None):
    f=load_feature_cache((donor if condition=='donor' else r)['feature_cache'],device='cuda:0')
    if condition=='zero':
        for stream in f.streams.values():stream.values.zero_()
    fl,ft,al,at=model.adapter_inputs(f)
    return interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)
def make_input(model,b,cfg,r,question=None,prefix_ids=None,condition='actual',donor=None):
    m=musical(model,b,cfg,r,condition,donor)
    q=question or r['question']
    ids=b.chat_ids([{'role':'user','content':q}],enable_thinking=False,add_generation_prompt=True)
    inp=compose_question_embeddings(m,ids,b.embedding_layer)
    if prefix_ids:
        v=torch.tensor([prefix_ids],device=inp.device,dtype=torch.long)
        inp=torch.cat((inp,b.embedding_layer(v)),dim=1)
    return inp
def batch(b,inputs,limit):
    n=max(x.shape[1] for x in inputs);d=inputs[0].shape[-1]
    pad=inputs[0].new_zeros((len(inputs),n,d));mask=torch.zeros((len(inputs),n),dtype=torch.long,device=pad.device)
    for i,x in enumerate(inputs):pad[i,-x.shape[1]:]=x[0];mask[i,-x.shape[1]:]=1
    clear_rotary_state(b);t=time.perf_counter()
    ids=b.model.generate(inputs_embeds=pad,attention_mask=mask,max_new_tokens=limit,do_sample=False,
                         eos_token_id=b.eos_token_id,pad_token_id=b.tokenizer.pad_token_id)
    torch.cuda.synchronize();elapsed=time.perf_counter()-t
    return [decode_generation(b,ids[i:i+1],limit)|{'input_tokens':inputs[i].shape[1],
      'batch_latency_s':elapsed,'batch_size':len(inputs),'amortized_latency_s':elapsed/len(inputs)} for i in range(len(inputs))]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['guidance','standalone','original'],required=True);ap.add_argument('--batch-size',type=int,default=4);ap.add_argument('--escaped-guide',action='store_true');ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1);args=ap.parse_args()
    freeze();rows=read(OUT/'manifest.jsonl');model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    jobs=[]
    for e in rows:
        d=e['duration_s']
        tasks=['joint_list'] if args.phase in ('guidance','original') else (['beat_list','downbeat_list'] if d in (10,20) else [])
        for task in tasks:jobs.append((e,task))
    jobs=jobs[args.shard::args.shards]
    path=OUT/('guidance_escaped_newline.jsonl' if args.escaped_guide else f'{args.phase}_{args.shard}.jsonl')
    done={(r['id'],r['task']) for r in read(path)} if path.exists() else set()
    groups=collections.defaultdict(list)
    for e,t in jobs:
        if (e['id'],t) not in done:groups[e['duration_s'],t].append((e,t))
    with torch.inference_mode(),path.open('a') as f:
        for (d,t),group in groups.items():
            size=min(args.batch_size,4 if d>=20 else 8);limit=1200 if d>=20 else 512
            for j in range(0,len(group),size):
                chunk=group[j:j+size]
                inp=[make_input(model,b,cfg,e['rows'][t],e['rows'][t]['question']+((GUIDE.replace('B\n<seconds>', 'B'+chr(92)+'n<seconds>') if args.escaped_guide else GUIDE) if args.phase=='guidance' else '')) for e,t in chunk]
                pred=batch(b,inp,limit)
                for (e,t),p in zip(chunk,pred):
                    f.write(json.dumps({'id':e['id'],'task':t,'condition':args.phase,**p})+'\n');f.flush()
                del inp,pred
                if j%40==0:print(args.phase,d,t,j,len(group),flush=True)
if __name__=='__main__':main()
