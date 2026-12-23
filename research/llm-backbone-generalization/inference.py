"""Generate native answers on frozen development panels, with optional local windows."""
import argparse, collections, importlib.util, json, os, sys, time
from pathlib import Path
import torch
from train import ROOT, MODELS, load, sha
from scripts.eval_sis_arm import load_feature_cache
from beatllm.encoders.base import FeatureStream
from beatllm.backbones.qwen import generate
from beatllm.tasks import row_question
import dataclasses
D=Path('experiments/llm_backbone_generalization')
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sliced(f,start,end):
    streams={}
    for name,s in f.streams.items():
        t=s.times_s if s.times_s.ndim==2 else s.times_s[None]
        valid=s.valid if s.valid is not None else torch.ones_like(t,dtype=torch.bool)
        take=valid[0] & (t[0]>=start-1e-6) & (t[0]<end-1e-6)
        streams[name]=FeatureStream(s.values[:,take],(t[:,take]-start).clamp_min(0),
            torch.ones((1,int(take.sum())),device=t.device,dtype=torch.bool),name,s.metadata)
    out=dataclasses.replace(f,streams=streams,duration_s=end-start,excerpt_start_s=f.excerpt_start_s+start)
    out.validate();return out
def windows(d):
    starts=[0]
    while starts[-1]+5<d:starts.append(starts[-1]+4)
    ends=[min(d,s+5) for s in starts]
    bounds=[0]+[(ends[i]+starts[i+1])/2 for i in range(len(starts)-1)]+[d]
    return [(s,e,bounds[i],bounds[i+1]) for i,(s,e) in enumerate(zip(starts,ends))]
def clear(b):
    for mod in b.model.modules():
        if 'rope_deltas' in mod.__dict__:mod.__dict__['rope_deltas']=None
def one(model,b,f,q,limit):
    clear(b)
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i);torch.cuda.reset_peak_memory_stats(i)
    t=time.perf_counter()
    pred=model.generate(f,q,max_new_tokens=limit,use_cache=True)
    for i in range(torch.cuda.device_count()):torch.cuda.synchronize(i)
    return {k:pred[k] for k in ('text','raw_token_ids','eos','truncated','generated_tokens','input_tokens','musical_tokens')}|{
        'seconds':time.perf_counter()-t,
        'peak_gib':[torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())]}
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=[*MODELS,'o2'],required=True)
    p.add_argument('--step',type=int,default=3000);p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--panels',default='canonical5_official_features,relational,matched5,matched10,matched20,matched30,meter96,phase96,matchedqa5,matchedqa10,matchedqa20,matchedqa30')
    a=p.parse_args()
    if a.model=='o2':
        ck=Path('/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/research/continuation_optimizer_audit/runs/O2/step-000250.pt')
        assert sha(ck)=='36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d'
        state=torch.load(ck,map_location='cpu',weights_only=False)
    else:
        ck=ROOT/'checkpoints'/a.model/f'step-{a.step:06d}.pt'
        state=torch.load(ck,map_location='cpu',weights_only=True)
        assert state['model']==a.model and state['manifest_sha']==sha(D/'train.jsonl')
    model,adapter,b,dev=load('qwen9' if a.model=='o2' else a.model)
    adapter.load_state_dict(state['adapter']);adapter.eval();b.model.eval()
    del state
    ids=set(json.loads((D/'diagnostic_ids.json').read_text())) if a.diagnostic else None
    panels=set(a.panels.split(','))
    out=ROOT/'logs'/f'eval_{a.model}_{a.step}_{"diag" if a.diagnostic else "full"}.jsonl'
    done={(r['index'],r['mode']) for r in read(out)} if out.exists() else set()
    for r in read(D/'dev.jsonl'):
        if r['panel'] not in panels or (ids is not None and r['index'] not in ids):continue
        row=r['row'];d=float(row['duration_s']);task=row['task']
        modes=['A']+(['B'] if d>5 else [])
        if all((r['index'],m) in done for m in modes):continue
        load_start=time.perf_counter()
        f=load_feature_cache(row['feature_cache'],device=dev)
        torch.cuda.synchronize()
        cache_seconds=time.perf_counter()-load_start
        with torch.inference_mode(),out.open('a') as stream:
            for mode in modes:
                if (r['index'],mode) in done:continue
                mode_start=time.perf_counter()
                limit=1200 if d>=20 and task.endswith('_list') else 512 if task.endswith('_list') else 64
                if mode=='A':
                    pred=one(model,b,f,row_question(row),limit);parts=None
                elif 'reference_template' in row:
                    # Select a window using only the question reference, never the answer.
                    start=min(max(int(row['reference_frame'])-125,0),round(d*50)-250)/50
                    local_ref=(int(row['reference_frame'])-round(start*50))/50
                    question=row['reference_template'].format(t=f'{local_ref:.2f}')
                    pred=one(model,b,sliced(f,start,start+5),question,limit)
                    pred.update(local_offset_s=start,local_question=question);parts=None
                else:
                    parts=[]
                    for s,e,lo,hi in (windows(d) if task.endswith('_list') else [(s,min(s+5,d),s,min(s+5,d)) for s in range(0,int(d),5)]):
                        sf=sliced(f,s,e)
                        z=one(model,b,sf,row_question(row),512 if task.endswith('_list') else 64)
                        parts.append(dict(start=s,end=e,owned=[lo,hi],**z))
                    pred={}
                rec=dict(index=r['index'],panel=r['panel'],mode=mode,task=task,
                         recording_id=row['recording_id'],duration_s=d,**pred)
                if parts is not None:rec['windows']=parts
                rec['cache_load_seconds']=cache_seconds
                rec['cached_e2e_seconds']=cache_seconds+time.perf_counter()-mode_start
                stream.write(json.dumps(rec)+'\n');stream.flush()
        if r['index']%50==0:print(a.model,a.step,r['index'],flush=True)
        del f
if __name__=='__main__':main()
