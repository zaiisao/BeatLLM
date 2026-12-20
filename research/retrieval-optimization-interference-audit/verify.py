"""Validate output completeness and restoration without loading model weights."""
import json
from pathlib import Path
OUT=Path("experiments/retrieval_optimization_interference_audit")
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def main():
    labels=json.loads((OUT/'full_selection.json').read_text())['labels'];checks={}
    for label in ['O2']+[f'{a}:{s}' for a in 'ABC' for s in (50,100,150,200,250)]:
        p=OUT/'trajectories'/(label.replace(':','_')+'.jsonl')
        rows=read(p);assert sorted(r['index'] for r in rows)==list(range(40));checks['trajectory:'+label]=len(rows)
    for label in labels:
        for mode in ['direct']+(['structured_'+label[0]] if label!='O2' and label[0] in 'BC' else []):
            p=OUT/'full_predictions'/(label.replace(':','_')+'_'+mode+'.jsonl')
            rows=read(p);expected=2311 if mode=='direct' else 600
            assert len(rows)==expected and len({r['index'] for r in rows})==expected,(p,len(rows),expected)
            checks['full:'+label+':'+mode]=len(rows)
    for name,n in [('gradient_alignment',28),('temporary_updates',63),('evidence_interventions',240),
                   ('prefix_interventions',180),('teacher_forced',60),('functional_generation',132),
                   ('representation_behavior',196)]:
        rows=read(OUT/(name+'.jsonl'));assert len(rows)==n,(name,len(rows),n);checks[name]=len(rows)
        if name=='temporary_updates':assert all(r['restored'] for r in rows)
    (OUT/'completion_verification.json').write_text(json.dumps({'passed':True,'counts':checks},indent=2)+'\n')
if __name__=='__main__':main()
