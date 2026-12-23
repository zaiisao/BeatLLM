"""Fixed development monitoring during training; no checkpoint selection by pilot rank."""
import json, statistics
from pathlib import Path
import torch
from inference import D, read, one
from score import truth, parsed, track, qa
from scripts.eval_sis_arm import load_feature_cache
from train import ROOT

def run(model,a,b,dev,name,step):
    rows=read(D/'dev.jsonl')
    ids=set(json.loads((D/'diagnostic_ids.json').read_text()))
    selected=[r for r in rows if r['index'] in ids and
              (r['panel'] in ('canonical5_official_features','relational','meter96')
               or r['panel']=='matched30' and r['row']['task']=='joint_list')]
    path=ROOT/'logs'/f'stage_{name}_{step}.jsonl'
    if path.exists():raise RuntimeError(f'stage output already exists: {path}')
    a.eval();b.model.eval();cache={};scores=[]
    tmp=path.with_suffix('.partial')
    with torch.inference_mode(),tmp.open('w') as out:
        for entry in selected:
            r=entry['row'];d=float(r['duration_s']);task=r['task']
            f=load_feature_cache(r['feature_cache'],device=dev)
            z=one(model,b,f,r['question'],1200 if d>=20 and task.endswith('_list') else 512 if task.endswith('_list') else 64)
            if task.endswith('_list'):
                ev,valid=parsed(z['text'],d,z['eos'],task)
                met=track(ev,truth(r,cache),task)
            else:answer=qa(z['text'],z['eos'],r);valid=answer['valid'];met={}
            rec=dict(index=entry['index'],panel=entry['panel'],task=task,recording_id=r['recording_id'],
                     valid=valid,metrics=met,**z)
            if not task.endswith('_list'):rec['qa']=answer
            out.write(json.dumps(rec)+'\n');out.flush();scores.append(rec)
    tmp.replace(path)
    joint=[r for r in scores if r['panel']=='canonical5_official_features' and r['task']=='joint_list']
    f=[r['metrics'][k]['f'] for r in joint for k in ('beat50','downbeat50')]
    stop=step==1000 and bool(joint) and not any(r['valid'] for r in joint) and statistics.mean(f)<.10
    print('stage',name,step,'joint_n',len(joint),'mean_f50',statistics.mean(f) if f else None,'stop',stop,flush=True)
    a.train();b.model.train()
    for mod in b.model.modules():
        if isinstance(mod,torch.nn.Dropout):mod.eval()
    return stop
