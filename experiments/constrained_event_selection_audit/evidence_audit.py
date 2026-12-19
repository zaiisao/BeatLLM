"""Post-selection diagnostics using gold labels. Never used to construct candidates."""
from collections import Counter, defaultdict
import json
from evaluate import ROOT, read, events, oracle
from analyze import interval

def near(a,b):
    if a=='NONE' or b=='NONE': return a==b
    return abs(float(a)-float(b))<=.05000001

def main():
    out={}
    for source in ('gt','native','o2'):
        d=ROOT/source
        if not (d/'C.jsonl').exists():continue
        panel={r['index']:r for r in read(d/'panel.jsonl')}
        pred={r['index']:r for r in read(d/'C.jsonl')}
        counts=Counter(); strata=defaultdict(list); rows=[]
        for i,r in panel.items():
            ev=events(r['event_text']); gold=r['expected_answer']
            det=oracle(r['task'],r['reference_time_s'],ev)
            if gold=='NONE':
                category='none_target_oracle_correct' if det=='NONE' else 'none_target_oracle_false_positive'
            else:
                target_type='DB' if r['task'] not in ('first_after','last_before') else None
                present=any((target_type is None or typ==target_type) and near(s,gold) for s,typ in ev)
                category=('target_present' if present else 'target_missing')+('_oracle_correct' if near(det,gold) else '_oracle_wrong')
            counts[category]+=1
            strata[category].append(pred[i]['w50'])
            rows.append(dict(index=i,category=category,oracle_answer=det,oracle_w50=near(det,gold),
                             constrained_w50=pred[i]['w50']))
        out[source]=dict(counts=counts,constrained_accuracy_by_category={k:sum(v)/len(v) for k,v in strata.items()})
        (d/'evidence_diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (ROOT/'evidence_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
