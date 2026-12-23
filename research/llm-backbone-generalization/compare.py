"""Produce paired comparisons, consistency measures and cost summaries from scored rows."""
import collections, json, statistics
from pathlib import Path
from score import D,read,write,paired,ci
from beatllm.evaluation.continuous import match_seconds

def mean(x):return statistics.mean(x) if x else None
def main():
    models=[m for m in ('qwen9','qwen27','qwen4','mistral7','o2') if (D/(m+'_recordings.jsonl')).exists()]
    data={m:read(D/(m+'_recordings.jsonl')) for m in models}
    manifest=read(D/'dev.jsonl')
    result={};consistency_summary={}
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
                crop=manifest[r['index']]['row']
                key=(r['panel'],r['mode'],r['recording_id'],crop['start_frame'],crop['duration_s'])
                assert r['task'] not in groups[key], 'duplicate crop task'
                groups[key][r['task']]=r
        consistency=[]
        for (panel,mode,rid,start_frame,duration),g in groups.items():
            if 'joint_list' not in g:continue
            joint=g['joint_list']['events']
            for task,kind in [('beat_list','beat'),('downbeat_list','downbeat')]:
                if task not in g:continue
                a=[t for t,k in g[task]['events']]
                b=[t for t,k in joint if kind=='beat' or k=='DB']
                z=match_seconds(a,b,.050000001)
                consistency.append(dict(panel=panel,mode=mode,recording_id=rid,start_frame=start_frame,
                                        duration_s=duration,kind=kind,f50=z.f1))
        write(D/(m+'_consistency.jsonl'),consistency)
        grouped=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in consistency:
            grouped[r['panel'],r['mode'],r['kind']][r['recording_id']].append(r['f50'])
        consistency_summary[m]={
            '|'.join(key):dict(n_recordings=len(by_recording),
                n_crops=sum(map(len,by_recording.values())),
                macro_f50=mean([mean(v) for v in by_recording.values()]),
                ci95=ci([mean(v) for v in by_recording.values()]))
            for key,by_recording in grouped.items()}
    (D/'consistency_summary.json').write_text(json.dumps(consistency_summary,indent=2)+'\n')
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
    lines+=['','## Matched duration comparison','',
        'Joint tracking F50, recording macro (%). Delta is local minus full in percentage points; '
        'intervals use paired recording resampling. At 5s only the shared input is evaluated.',
        '', '| Backbone | Duration | Beat full | Beat local | Beat delta [95% CI] | '
        'Downbeat full | Downbeat local | Downbeat delta [95% CI] |',
        '|---|---:|---:|---:|---|---:|---:|---|']
    for m in models:
        summary=json.loads((D/(m+'_summary.json')).read_text())
        for duration in (5,10,20,30):
            panel='matched'+str(duration)
            full=summary.get(panel+'|A|joint_list')
            if full is None:continue
            local=summary.get(panel+'|B|joint_list')
            cells=[]
            for kind in ('beat50','downbeat50'):
                a=full['metrics'][kind]['f']
                b=local['metrics'][kind]['f'] if local else None
                contrast=result[m+'_B_minus_A'].get(panel+'|B|joint_list|'+kind)
                delta='—'
                if contrast:
                    lo,hi=contrast['ci95']
                    delta=f"{100*contrast['difference']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
                cells.extend([pct(a),pct(b),delta])
            lines.append(f"| {m} | {duration}s | " + ' | '.join(cells) + ' |')
    lines+=['','## Tracking detail','',
        'Recording macro F scores and precision/recall; timing MAE is pooled over matched events in ms. '
        'Strict F50 assigns zero to invalid outputs. Pooled F50 is computed from event counts.',
        '', '| Backbone | Panel | Mode | Task | Event | F20 | F50 | F70 | P50 | R50 | MAE ms | Pooled F50 | Strict F50 |',
        '|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def num(x):return '—' if x is None else f'{x:.2f}'
    for m in models:
        summary=json.loads((D/(m+'_summary.json')).read_text())
        for key,z in sorted(summary.items()):
            panel,mode,task=key.split('|');met=z.get('metrics',{})
            for kind in ('beat','downbeat'):
                if kind+'50' not in met:continue
                v=met[kind+'50']
                lines.append(f"| {m} | {panel} | {mode} | {task} | {kind} | "
                    f"{pct(met[kind+'20']['f'])} | {pct(v['f'])} | {pct(met[kind+'70']['f'])} | "
                    f"{pct(v['p'])} | {pct(v['r'])} | {num(v.get('pooled_mae_ms'))} | "
                    f"{pct(v.get('pooled_f'))} | {pct(v.get('strict_zero_invalid_f'))} |")
    lines+=['','## Standalone versus joint consistency','',
        'F50 between predictions for identical crops; recording macro. Only crops with both outputs are included.',
        '', '| Backbone | Panel | Mode | Event | Crops | Recordings | F50 | 95% CI |',
        '|---|---|---|---|---:|---:|---:|---|']
    for m,groups in consistency_summary.items():
        for key,z in sorted(groups.items()):
            panel,mode,kind=key.split('|')
            lo,hi=z['ci95']
            lines.append(f"| {m} | {panel} | {mode} | {kind} | {z['n_crops']} | "
                         f"{z['n_recordings']} | {pct(z['macro_f50'])} | {pct(lo)}–{pct(hi)} |")
    (D/'TABLES.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
