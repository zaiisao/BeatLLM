"""Summarize strict and historical scores, paired by question and clustered by recording."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from evaluate import ROOT, SOURCE, read, write, events, oracle, permissive, strict

def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')

def interval(diffs, rows, seed=20261218, n=10000):
    groups = defaultdict(list)
    for d, r in zip(diffs, rows):
        groups[r['recording_id']].append(float(d))
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n//500):
        ix = rng.integers(len(sums), size=(500,len(sums)))
        samples.extend(sums[ix].sum(1)/counts[ix].sum(1))
    return dict(diff=float(np.mean(diffs)), ci95=np.quantile(samples,[.025,.975]).tolist(),
                recordings=len(groups), questions=len(rows))

def summarize(rs, panel):
    nums=[r for r in rs if panel[r['index']]['expected_answer']!='NONE']
    nones=[r for r in rs if panel[r['index']]['expected_answer']=='NONE']
    avg=lambda rr,k: float(np.mean([r[k] for r in rr])) if rr else None
    return dict(n=len(rs), numerical_n=len(nums), none_n=len(nones),
        w50=avg(rs,'w50'), numerical_w50=avg(nums,'w50'), none_accuracy=avg(nones,'w50'),
        exact=avg(rs,'exact'), strict_valid=avg(rs,'strict_valid'), truncation=avg(rs,'truncated'),
        permissive_w50=avg(rs,'permissive_w50'), wrong_type=avg(rs,'wrong_type'),
        wrong_direction=avg(rs,'wrong_direction'), eligible_incorrect=avg(rs,'eligible_incorrect'),
        unlisted_numeric=avg(rs,'unlisted_numeric'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--evidence',default='gt')
    a=p.parse_args()
    d=ROOT/a.evidence
    panel={r['index']:r for r in read(d/'panel.jsonl')}
    results={}
    for f in sorted(d.glob('*.jsonl')):
        if f.name in ('panel.jsonl','evidence_diagnostics.jsonl'):continue
        rs=read(f)
        if len(rs) not in (60,600):raise ValueError(f'Incomplete {f}: {len(rs)}')
        results[f.stem]={r['index']:r for r in rs}
    summary={}; breakdown={}
    for name, byid in results.items():
        rs=list(byid.values())
        summary[name]=summarize(rs,panel)
        breakdown[name]={}
        for field in ('task','duration_s','corpus','held_out_formulation'):
            groups=defaultdict(list)
            for r in rs:groups[str(panel[r['index']][field])].append(r)
            breakdown[name][field]={k:summarize(v,panel) for k,v in groups.items()}
    contrasts={}
    contingency={}
    for name, byid in results.items():
        if name=='A':continue
        common=sorted(set(byid)&set(results['A']))
        if not common:continue
        contingency[name+'-A']={
            'both_correct':sum(results[name][i]['w50'] and results['A'][i]['w50'] for i in common),
            'only_condition_correct':sum(results[name][i]['w50'] and not results['A'][i]['w50'] for i in common),
            'only_A_correct':sum(not results[name][i]['w50'] and results['A'][i]['w50'] for i in common),
            'both_wrong':sum(not results[name][i]['w50'] and not results['A'][i]['w50'] for i in common)}
        contrasts[name+'-A']=interval([int(byid[i]['w50'])-int(results['A'][i]['w50']) for i in common],
                                       [panel[i] for i in common])
    # Compare ID permutation to the same 60 examples with chronological IDs.
    for name, base in [('D_random','D_constrained'),('E_random','E')]:
        if name not in results or base not in results:continue
        common=sorted(set(results[name])&set(results[base]))
        contrasts[name+'-'+base]=interval([int(results[name][i]['w50'])-int(results[base][i]['w50']) for i in common],
                                          [panel[i] for i in common])
        summary[base+'_matched_random_subset']=summarize([results[base][i] for i in common],panel)
    dump(d/'summary_metrics.json',summary)
    dump(d/'breakdowns.json',breakdown)
    dump(d/'paired_bootstrap.json',contrasts)
    dump(d/'paired_errors.json',contingency)
    if a.evidence=='gt':
        hist=read(SOURCE/'E1.jsonl')
        historic=dict(n=len(hist),historical_w50=float(np.mean([r['within_50ms'] for r in hist])),
            truncated=sum(r['truncated'] for r in hist),
            truncated_historical_incorrect=sum(r['truncated'] and not r['within_50ms'] for r in hist),
            strict_w50=float(np.mean([r['eos'] and strict(r['response'],'time',True) is not None and r['within_50ms'] for r in hist])))
        dump(d/'historical_e1.json',historic)
        good=[c for c in ('C','D_constrained','E') if c+'-A' in contrasts
              and contrasts[c+'-A']['diff']>=.05 and contrasts[c+'-A']['ci95'][0]>0]
        dump(d/'stage2_gate.json',dict(rule='At least 5 percentage points w50 improvement over A and paired 95% CI lower bound > 0 for C, D_constrained or E.',successful=good))
    else:
        dump(d/'evidence_quality.json',dict(oracle_w50=summary.get('F',{}).get('w50'),
            interpretation='F applies deterministic retrieval to the supplied list and scores against original GT targets.'))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
