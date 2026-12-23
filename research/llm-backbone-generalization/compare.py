"""Produce paired comparisons, consistency measures and cost summaries from scored rows."""
import collections, json, statistics
from pathlib import Path
from score import D,read,write,paired,ci
from beatllm.evaluation.continuous import match_seconds

def mean(x):return statistics.mean(x) if x else None
def main():
    models=[m for m in ('qwen9','qwen27','qwen4','mistral7','o2') if (D/(m+'_recordings.jsonl')).exists()]
    data={m:read(D/(m+'_recordings.jsonl')) for m in models}
    result={}
    for m,rs in data.items():
        if m!='qwen9' and 'qwen9' in data:
            base={(r['index'],r['mode']):r for r in data['qwen9']}
            result[m+'_minus_qwen9']=paired(rs,base)
        # A and B are identical at 5 seconds, so only compare long modes.
        b=[r for r in rs if r['mode']=='B']
        base={(r['index'],'B'):r for r in rs if r['mode']=='A'}
        result[m+'_B_minus_A']=paired(b,base)
        groups=collections.defaultdict(dict)
        for r in rs:
            if 'events' in r:
                key=(r['panel'],r['mode'],r['recording_id'])
                groups[key][r['task']]=r
        consistency=[]
        for (panel,mode,rid),g in groups.items():
            if 'joint_list' not in g:continue
            joint=g['joint_list']['events']
            for task,kind in [('beat_list','beat'),('downbeat_list','downbeat')]:
                if task not in g:continue
                a=[t for t,k in g[task]['events']]
                b=[t for t,k in joint if kind=='beat' or k=='DB']
                z=match_seconds(a,b,.050000001)
                consistency.append(dict(panel=panel,mode=mode,recording_id=rid,kind=kind,f50=z.f1))
        write(D/(m+'_consistency.jsonl'),consistency)
    (D/'paired_comparisons.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Measured development comparisons','','Recording macro F50; percentages. Each panel and mode is shown separately.','',
           '| Backbone | Panel | Mode | Task | N | Beat F50 | Downbeat F50 | Valid | QA within |',
           '|---|---|---|---|---:|---:|---:|---:|---:|']
    pct=lambda x:'—' if x is None else f'{100*x:.2f}'
    for m in models:
        summary=json.loads((D/(m+'_summary.json')).read_text())
        for key,z in sorted(summary.items()):
            panel,mode,task=key.split('|')
            met=z.get('metrics',{})
            lines.append(f"| {m} | {panel} | {mode} | {task} | {z['n']} | "
                f"{pct(met.get('beat50',{}).get('f'))} | {pct(met.get('downbeat50',{}).get('f'))} | "
                f"{pct(z['validity'])} | {pct(z.get('qa',{}).get('within'))} |")
    (D/'TABLES.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
