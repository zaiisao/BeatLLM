"""Paired recording bootstrap contrasts on the fixed training-monitoring panel."""
import collections, json, statistics
from score import D, ci
from train import ROOT

def read(p):return [json.loads(x) for x in p.open() if x.strip()]
def main():
    files={}
    for p in (ROOT/'logs').glob('stage_*.jsonl'):
        _,model,step=p.stem.split('_')
        files[model,int(step)]={r['index']:r for r in read(p)}
    out={}
    for (model,step),rows in sorted(files.items()):
        if model=='qwen9' or ('qwen9',step) not in files:continue
        ref=files['qwen9',step];groups=collections.defaultdict(lambda:collections.defaultdict(list))
        for index in sorted(rows.keys() & ref.keys()):
            a,b=rows[index],ref[index]
            assert (a['recording_id'],a['panel'],a['task'])==(b['recording_id'],b['panel'],b['task'])
            av={k:v['f'] for k,v in a['metrics'].items()}
            bv={k:v['f'] for k,v in b['metrics'].items()}
            av.update(valid=float(a['valid']),eos=float(a['eos']))
            bv.update(valid=float(b['valid']),eos=float(b['eos']))
            for k in ('within','exact'):
                if k in a.get('qa',{}) and k in b.get('qa',{}):
                    av['qa_'+k]=float(a['qa'][k]);bv['qa_'+k]=float(b['qa'][k])
            for k in av.keys() & bv.keys():
                groups[a['panel'],a['task'],k][a['recording_id']].append(av[k]-bv[k])
        result={}
        for key,by in sorted(groups.items()):
            values=[statistics.mean(v) for v in by.values()]
            result['|'.join(key)]=dict(n_recordings=len(values),
                difference=statistics.mean(values),ci95=ci(values))
        out[f'{model}_minus_qwen9_step{step}']=result
    # Within-backbone changes use exactly the same frozen monitoring rows.
    for model in sorted({m for m, _ in files}):
        steps = sorted(step for m, step in files if m == model)
        for earlier, later in zip(steps, steps[1:]):
            arows, brows = files[model, later], files[model, earlier]
            assert arows.keys() == brows.keys(), (model, earlier, later)
            groups = collections.defaultdict(lambda: collections.defaultdict(list))
            for index in sorted(arows):
                a, b = arows[index], brows[index]
                assert (a['recording_id'], a['panel'], a['task']) == (b['recording_id'], b['panel'], b['task'])
                av = {k: v['f'] for k, v in a['metrics'].items()}
                bv = {k: v['f'] for k, v in b['metrics'].items()}
                av.update(valid=float(a['valid']), eos=float(a['eos']))
                bv.update(valid=float(b['valid']), eos=float(b['eos']))
                for k in ('within', 'exact'):
                    if k in a.get('qa', {}) and k in b.get('qa', {}):
                        av['qa_' + k], bv['qa_' + k] = float(a['qa'][k]), float(b['qa'][k])
                for k in av.keys() & bv.keys():
                    groups[a['panel'], a['task'], k][a['recording_id']].append(av[k] - bv[k])
            result = {}
            for key, by in sorted(groups.items()):
                values = [statistics.mean(v) for v in by.values()]
                result['|'.join(key)] = dict(n_recordings=len(values),
                    difference=statistics.mean(values), ci95=ci(values))
            out[f'{model}_step{later}_minus_{model}_step{earlier}'] = result
    # Historical O2 is an additional reference, not a matched fresh training run.
    historical=D/'historical_o2_partial_recordings.jsonl'
    if historical.exists():
        baseline={r['index']:r for r in read(historical) if r['mode']=='A'}
        for (model,step),rows in sorted(files.items()):
            groups=collections.defaultdict(lambda:collections.defaultdict(list))
            for index in sorted(rows.keys() & baseline.keys()):
                a,b=rows[index],baseline[index]
                assert (a['recording_id'],a['panel'],a['task'])==(b['recording_id'],b['panel'],b['task'])
                av={k:v['f'] for k,v in a['metrics'].items()}
                bv={k:v['f'] for k,v in b.get('metrics',{}).items()}
                av['valid']=float(a['valid']);bv['valid']=float(b['valid'])
                if 'qa' in a and 'qa' in b:
                    for k in ('within','exact'):
                        av['qa_'+k]=float(a['qa'][k]);bv['qa_'+k]=float(b['qa'][k])
                for k in av.keys() & bv.keys():
                    groups[a['panel'],a['task'],k][a['recording_id']].append(av[k]-bv[k])
            result={}
            for key,by in sorted(groups.items()):
                values=[statistics.mean(v) for v in by.values()]
                result['|'.join(key)]=dict(n_recordings=len(values),
                    difference=statistics.mean(values),ci95=ci(values))
            out[f'{model}_step{step}_minus_historical_o2']=result
    (D/'stage_paired_comparisons.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
