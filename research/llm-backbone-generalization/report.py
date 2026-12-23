"""Build the study report from completed measurements only."""
import collections, json, statistics, time
from pathlib import Path
from score import D,read
from train import ROOT,sha
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def avg(v):return statistics.mean(v) if v else None
def main():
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
            curves[m]=[dict(step=i+len(rs[i:i+250]),mean_loss=avg([r['loss'] for r in rs[i:i+250]]),
                          mean_seconds=avg([r['seconds'] for r in rs[i:i+250]]))
                       for i in range(0,len(rs),250)]
    dump(D/'training_cost.json',costs);dump(D/'learning_curves.json',curves)
    for m in models:
        raw=sorted((ROOT/'logs').glob('eval_'+m+'_*.jsonl'))
        if raw:
            rs=read(raw[-1]);stats={}
            for mode in ('A','B'):
                rows=[r for r in rs if r['mode']==mode]
                parts=[v for r in rows for v in r.get('windows',[r])]
                stats[mode]=dict(n_questions=len(rows),n_generations=len(parts),
                    latency_seconds=sum(v.get('seconds',0) for v in parts),
                    mean_input_tokens=avg([v['input_tokens'] for v in parts]),
                    mean_output_tokens=avg([v['generated_tokens'] for v in parts]),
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
    lines+=['','See paired_comparisons.json for recording-clustered intervals and TABLES.md for task results. '
       'Differences between families also include tokenizer, pretraining and architecture effects. '
       'O2 is historical and has a different training lineage.','','## Conclusions and limits','',
       '1. Interface generalization is assessed from the independently trained adapters and their tracking and QA validity.',
       '2. Capacity effects require comparing the matched Qwen runs; paired intervals are in the comparison file.',
       '3. Broader understanding is assessed by relational, tempo, complete-bar and beat-position panels.',
       '4. The 4B comparison measures the smaller model at matched examples and updates.',
       '5. Local generation is evaluated on the same recordings for each backbone.',
       '6. Training cost and native token exposure are in training_cost.json; inference costs are reported separately.',
       '7. An ICME recommendation should use the complete matched results, uncertainty and cost together.']
    if len(models)<5:lines+=['','Some planned evaluations are missing. Conclusions about missing models remain open.']
    lines+=['','Protocol and limitations: PROTOCOL.md. Raw generations and stage records are compressed under artifacts/.']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    complete=[m for m in models if m=='o2' or (ROOT/'checkpoints'/m/'step-003000.pt').exists()]
    dump(D/'STATUS.json',dict(status='measured' if len(complete)==5 else 'partial',completed_full_evaluations=models,
        completed_training_runs=[m for m in complete if m!='o2'],branch='research/llm-backbone-generalization',
        note='See campaign and checkpoint artifacts for failures or early stops.'))
if __name__=='__main__':main()
