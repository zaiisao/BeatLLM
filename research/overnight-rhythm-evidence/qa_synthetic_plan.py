"""Fallback when naturally matched pairs lack coverage.

Only meter marginals are transplanted. Recipient beat-state probabilities
remain fixed; these are explicitly off-distribution sensitivity interventions.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from qa_plan import *
def main():
    man=freeze();lk=lookup();des={r['id']:descriptor(r,lk) for r in man['dev']};out=[]
    for r in man['dev'][:12]:
        a=des[r['id']];candidates={'same':[],'different':[]}
        for q in man['dev']:
            if q['id']==r['id']:continue
            b=des[q['id']]
            if a['bpm'] is None or b['bpm'] is None:continue
            dt=abs(a['bpm']-b['bpm'])
            if dt>10:continue
            sim=f1(a['times'],b['times'],.07)
            typ='same' if a['meter']==b['meter'] else 'different'
            candidates[typ].append((dt,-sim,q['id']))
        out.append(dict(id=r['id'],donors={k:(sorted(v)[0][2] if v else None) for k,v in candidates.items()},
            eligible_counts={k:len(v) for k,v in candidates.items()}))
    dump(OUT/'qa_synthetic_plan.json',dict(rule='Exploratory fallback after sparse natural matching: predicted meter same/different, <=10 BPM, rank by BPM difference then beat F70 and ID. No human labels. Marginal transfer preserves recipient beat-state probabilities; other streams conflict.',
        base_plan_sha256=sha(OUT/'qa_plan.json'),recipients=out))
if __name__=='__main__':main()
