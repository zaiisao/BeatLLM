"""Build the study report from completed measurements only."""
import collections, json, statistics, time
from pathlib import Path
from score import D,read,qa,recording_mean
from train import ROOT,sha
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def avg(v):return statistics.mean(v) if v else None
def main():
    from task_curves import main as task_curves
    task_curves()
    from stage_compare import main as stage_compare
    stage_compare()
    models=[m for m in ('qwen9','qwen27','qwen4','mistral7','o2') if (D/(m+'_summary.json')).exists()]
    summaries={m:json.loads((D/(m+'_summary.json')).read_text()) for m in models}
    costs={};curves={}
    for m in ('qwen9','qwen27','qwen4','mistral7'):
        log=ROOT/'logs'/('train_'+m+'.jsonl')
        if log.exists():
            rs=read(log);seconds=sum(r['seconds'] for r in rs)
            costs[m]=dict(updates=len(rs),seconds=seconds,gpu_seconds=seconds*(2 if m=='qwen27' else 1),
                examples_per_second=len(rs)/seconds if seconds else None,
                prompt_tokens=sum(r['prompt_tokens'] for r in rs),target_tokens=sum(r['target_tokens'] for r in rs),
                peak_gib=max((max(r['peak_gib']) for r in rs),default=0),
                mean_grad_norm=avg([r['grad_norm'] for r in rs]),
                clipping_fraction=avg([r['grad_norm']>1 for r in rs]))
            interrupted={'qwen9':'qwen9_paused_after_553.jsonl',
                         'qwen4':'qwen4_switched_gpu_aborted.jsonl'}.get(m)
            extra=ROOT/'logs'/interrupted if interrupted else None
            discarded=[]
            if extra and extra.exists():
                prior=read(extra)
                discarded=prior[len(rs):] if m=='qwen9' else prior
                # The archived Qwen9 log includes the first 500 matched updates.
                if m=='qwen9':discarded=[r for r in prior if r['step']>500]
            costs[m]['discarded_updates']=len(discarded)
            costs[m]['discarded_gpu_seconds']=sum(r['seconds'] for r in discarded)
            costs[m]['actual_training_gpu_seconds']=costs[m]['gpu_seconds']+costs[m]['discarded_gpu_seconds']
            curves[m]=[dict(step=i+len(rs[i:i+250]),mean_loss=avg([r['loss'] for r in rs[i:i+250]]),
                          mean_seconds=avg([r['seconds'] for r in rs[i:i+250]]))
                       for i in range(0,len(rs),250)]
    stages={}
    manifest=read(D/'dev.jsonl')
    for path in sorted((ROOT/'logs').glob('stage_*.jsonl')):
        rs=read(path);groups=collections.defaultdict(list)
        for r in rs:
            if r['metrics']:
                for k,v in r['metrics'].items():
                    if k.endswith('50'):groups[r['panel']+'|'+r['task']+'|'+k].append(v['f'])
            else:
                met=qa(r['text'],r['eos'],manifest[r['index']]['row'])
                groups[r['panel']+'|'+r['task']+'|within'].append(met['within'])
        stages[path.stem]={k:dict(n=len(v),mean=avg(v)) for k,v in groups.items()}
    # Express the same fixed development stages against measured training compute.
    compute={}
    for stage,groups in stages.items():
        _,model,step=stage.split('_');step=int(step)
        path=ROOT/'logs'/('train_'+model+'.jsonl')
        if not path.exists():continue
        updates=read(path)[:step]
        seconds=sum(r['seconds'] for r in updates)*(2 if model=='qwen27' else 1)
        joint='canonical5_official_features|joint_list|'
        beat=groups.get(joint+'beat50',{}).get('mean')
        down=groups.get(joint+'downbeat50',{}).get('mean')
        if beat is not None and down is not None:
            compute.setdefault(model,[]).append(dict(step=step,training_gpu_hours=seconds/3600,
                beat_f50=beat,downbeat_f50=down,mean_f50=(beat+down)/2))
    for points in compute.values():points.sort(key=lambda z:z['step'])
    shared={}
    if len(compute)>1:
        cap=min(max(p['training_gpu_hours'] for p in v) for v in compute.values())
        shared=dict(max_common_gpu_hours=cap,latest_observed_by_model={
            m:max((p for p in v if p['training_gpu_hours']<=cap+1e-9),
                  key=lambda p:p['step'],default=None) for m,v in compute.items()},
            note='Last observed stage within common training GPU time; exposure differs, no interpolation.')
    dump(D/'compute_curves.json',dict(stages=compute,common_budget=shared))
    dump(D/'training_cost.json',costs);dump(D/'learning_curves.json',dict(training=curves,development=stages))
    for m in models:
        raw=sorted((ROOT/'logs').glob('eval_'+m+'_*.jsonl'))
        if raw:
            rs=read(raw[-1]);stats={}
            for mode in ('A','B'):
                rows=[r for r in rs if r['mode']==mode]
                parts=[v for r in rows for v in r.get('windows',[r])]
                stats[mode]=dict(n_questions=len(rows),n_generations=len(parts),
                    latency_seconds=sum(v.get('seconds',0) for v in parts),
                    timed_generations=sum('seconds' in v for v in parts),
                    cached_e2e_seconds=sum(r['cached_e2e_seconds'] for r in rows if 'cached_e2e_seconds' in r),
                    cached_e2e_questions=sum('cached_e2e_seconds' in r for r in rows),
                    mean_input_tokens=avg([v['input_tokens'] for v in parts if 'input_tokens' in v]),
                    mean_output_tokens=avg([v['generated_tokens'] for v in parts if 'generated_tokens' in v]),
                    peak_gib=max((max(v.get('peak_gib',[0])) for v in parts),default=0))
            dump(D/(m+'_inference_cost.json'),stats)
    cmp=json.loads((D/'paired_comparisons.json').read_text()) if (D/'paired_comparisons.json').exists() else {}
    lines=['# BeatLLM backbone generalization and scaling','','## Measured development results','',
      'Values below are recording macro percentages. Five-second canonical joint tracking is the primary matched comparison. The 30-second rows compare full generation (A) with local generation (B).','',
      '| Backbone | 5s beat F50 | 5s downbeat F50 | 30s A beat / downbeat | 30s B beat / downbeat |',
      '|---|---:|---:|---:|---:|']
    pct=lambda x:'—' if x is None else f'{100*x:.2f}'
    def pair(m,key):
        z=summaries[m].get(key,{}).get('metrics',{})
        return [z.get(k,{}).get('f') for k in ('beat50','downbeat50')]
    def fmt(v):return ' / '.join(pct(x) for x in v)
    for m in models:
        a=pair(m,'canonical5_official_features|A|joint_list')
        lines.append(f"| {m} | {pct(a[0])} | {pct(a[1])} | {fmt(pair(m,'matched30|A|joint_list'))} | {fmt(pair(m,'matched30|B|joint_list'))} |")
    lines+=['','## Interpretation','']
    if 'qwen9' in models:
        base=pair('qwen9','canonical5_official_features|A|joint_list')
        for m in models:
            if m=='qwen9':continue
            x=pair(m,'canonical5_official_features|A|joint_list')
            if None not in x+base:
                lines.append(f"- {m} minus fresh Qwen9: beat {100*(x[0]-base[0]):+.2f} pp, downbeat {100*(x[1]-base[1]):+.2f} pp.")
    for m in models:
        a=pair(m,'matched30|A|joint_list');b=pair(m,'matched30|B|joint_list')
        if None not in a+b:lines.append(f"- {m} local minus full at 30s: beat {100*(b[0]-a[0]):+.2f} pp, downbeat {100*(b[1]-a[1]):+.2f} pp.")
    lines+=['','## Musical understanding','',
        '| Backbone | Relational within 50 ms | Tempo within 0.51 BPM | Complete bars exact | Beat position exact |',
        '|---|---:|---:|---:|---:|']
    def qa_group(m,panel,field):
        group=[r for r in read(D/(m+'_recordings.jsonl')) if r['panel']==panel and r['mode']=='A' and 'qa' in r]
        return recording_mean(group,lambda r:r['qa'][field])
    for m in models:
        tempo=summaries[m].get('canonical5_official_features|A|overall_tempo',{}).get('qa',{}).get('within')
        lines.append(f"| {m} | {pct(qa_group(m,'relational','within'))} | {pct(tempo)} | "
                     f"{pct(qa_group(m,'meter96','exact'))} | {pct(qa_group(m,'phase96','exact'))} |")
    lines+=['','## Conclusions and limits','',
       '- **Generalization:** tracking and QA values above measure transfer through the native interface.',
       '- **Capacity:** paired differences and 95% intervals are in paired_comparisons.json. '
       'The 27B model also differs in pretraining and revision.',
       '- **Smaller backbone:** compare Qwen4 against Qwen9 on both tracking and QA; matched examples do not imply matched compute.',
       '- **Local generation:** the 30-second differences above compare the same recordings. '
       'B uses local adaptation and generation after full-source encoding.']
    if 'qwen27' in costs and 'qwen9' in costs and costs['qwen9']['gpu_seconds']:
        ratio=costs['qwen27']['gpu_seconds']/costs['qwen9']['gpu_seconds']
        lines.append(f'- **Compute:** Qwen27 used {ratio:.2f} times the training GPU seconds of Qwen9, excluding loading and evaluation.')
    candidates=[]
    if 'qwen9' in models:
        for m in models:
            if m in ('qwen9','o2'):continue
            contrasts=cmp.get(m+'_minus_qwen9',{})
            beats=contrasts.get('canonical5_official_features|A|joint_list|beat50')
            downs=contrasts.get('canonical5_official_features|A|joint_list|downbeat50')
            qa_keys=[k for k in contrasts if k.startswith('relational|A|') and k.endswith('|within')]
            qa_delta=avg([contrasts[k]['difference'] for k in qa_keys])
            if beats and downs:
                lines.append(f"- **{m} vs Qwen9:** beat {100*beats['difference']:+.2f} pp "
                  f"[{100*beats['ci95'][0]:+.2f}, {100*beats['ci95'][1]:+.2f}], "
                  f"downbeat {100*downs['difference']:+.2f} pp "
                  f"[{100*downs['ci95'][0]:+.2f}, {100*downs['ci95'][1]:+.2f}].")
                if beats['ci95'][0]>0 and downs['ci95'][0]>0 and qa_delta is not None and qa_delta>=-.02:
                    candidates.append(m)
                if m=='qwen4':
                    competitive=beats['ci95'][0]>=-.02 and downs['ci95'][0]>=-.02
                    lines.append('- Qwen4 meets the prespecified 2 pp tracking competitiveness margin.'
                        if competitive else '- Qwen4 does not establish competitiveness within the 2 pp tracking margin.')
        pick=min(candidates,key=lambda m:costs.get(m,{}).get('gpu_seconds',float('inf'))) if candidates else 'qwen9'
        lines.append(f'- **ICME recommendation:** use {pick}. Selection requires positive paired lower bounds '
            'for both canonical joint F50 metrics and no more than 2 pp loss in mean relational accuracy; '
            'among qualifying alternatives prefer lower training GPU time. This is a development recommendation.')
    lines+=['', 'TABLES.md contains task results; training_cost.json, compute_curves.json, compute_budget_pairs.json and inference cost files contain resource measurements. '
       'Native tokenization, architecture and pretraining vary between families. O2 has a different training lineage. '
       'The finite schedule does not establish convergence. Long tempo and bar results for B are aggregation proxies.']
    if len(models)<5:lines+=['','Some planned evaluations are missing. Conclusions about missing models remain open.']
    lines+=['','Protocol and limitations: PROTOCOL.md. Raw generations and stage records are compressed under artifacts/.']
    diag=D/'diagnostic_summary.json'
    if diag.exists():
        lines+=['','## Conditional diagnostics','',
          'Mean token log probability differences on matched reference strings; intervals resample recordings. '
          'These small panels diagnose sensitivity and do not establish broad equivalence.','',
          '| Backbone | Contrast | Recordings | Difference | 95% CI |','|---|---|---:|---:|---|']
        for m,z in json.loads(diag.read_text()).items():
            for key,v in z['paired_contrasts'].items():
                lo,hi=v['ci95']
                lines.append(f"| {m} | {key} | {v['n_recordings']} | "
                    f"{v['mean_token_logp_difference']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    complete=[m for m in models if m=='o2' or (ROOT/'checkpoints'/m/'step-003000.pt').exists()]
    dump(D/'STATUS.json',dict(status='measured' if len(complete)==5 else 'partial',completed_full_evaluations=models,
        completed_training_runs=[m for m in complete if m!='o2'],branch='research/llm-backbone-generalization',
        note='See campaign and checkpoint artifacts for failures or early stops.'))
if __name__=='__main__':main()
