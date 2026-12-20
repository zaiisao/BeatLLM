"""Render measured audit results. Interpretation is kept in decision.md."""
import json,statistics,collections
from common import OUT
from bundles import read
def load(name):return json.loads((OUT/name).read_text())
def mean(xs):return statistics.mean(xs) if xs else None
def pct(x):return '—' if x is None else f'{100*x:.2f}%'
def num(x):return '—' if x is None else f'{x:.4f}'
def main():
    h=load('historical_verification.json');n=load('matched_neighbor_summary.json');t=load('training_target_summary.json')
    lines=['# BeatLLM retrieval and optimization interference audit','',
      (OUT/'decision.md').read_text().strip(),'',
      '## Provenance and scope','',
      'The model uses frozen Qwen3.5-9B at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, frozen Explore This features and the existing 3,139,066-parameter adapter. O2-250 and all 15 A/B/C milestone hashes are recorded in `inventory.json`. The O2 hash matches the canonical SHA-256. No updated checkpoints are saved. All model changes in the gradient diagnostic are temporary and restoration is hash-verified.',
      '',
      'The diagnostic panel was frozen by metadata hash before checkpoint scoring. It has 40 rows from four recordings, with all five tracking/tempo tasks and five relational tasks represented at each duration. Each duration has one distinct corpus, so duration and corpus are confounded. The update bundles use four distinct training recordings, and the loss readout uses four separate development recordings. This small panel supports exploratory contrasts. The 829-row five-second panel and 10/20/30-second development panels are summarized separately. The official-feature 829 rows match the legacy row keys, while the cache-rewritten files have different byte hashes. See `full_freeze.json`.',
      '',
      '## Historical verification','',
      f"Arm C over {h['n']} questions gives previous {pct(h['previous_accuracy'])}, next {pct(h['next_accuracy'])}, both {pct(h['both_accuracy'])}, answer consistency {pct(h['answer_consistency'])}, and {pct(h['answer_correct_given_both'])} answer accuracy when both neighbors are correct. Deterministic retrieval from O2 and native lists gives {pct(n['o2'])} and {pct(n['native'])} both-neighbor accuracy.",
      '',
      '| Arm | Tracking | Tempo/bar | Relational | Tokens | Clipped | Mean relational answer loss |','|---|---:|---:|---:|---:|---:|---:|']
    for a in 'ABC':
        z=h[a];lines.append(f"| {a} | {z['tracking']} | {z['tempo_and_meter']} | {z['relational']} | {z['tokens']} | {pct(z['clipped_fraction'])} | {num(z['mean_relational_answer_loss'])} |")
    lines+=['',f"The training target audit checked {t['n']} relational rows. {t['reference_equals_event']} reference timestamps coincide with an event. {t['strict_neighbors_derive_target']} targets can be derived from strict neighbors and {t['full_operation_matches']} agree exactly with the quantized annotation operation. All {t['intermediate_matches_annotations']} supplied intermediate fields match their quantized annotations. One nearest-event target is at the reference itself. Two target/annotation differences are 20 ms. Historical targets were preserved.",
      '', '## Checkpoint trajectories','',
      'F50 values below are row means on the fixed diagnostic, with joint beat and downbeat shown separately. Full details, validity, truncation, F20/F70, precision, recall and timing errors are in `trajectory_summary.json`. Training windows are in `training_windows.json` and `loss_vs_generation.json`.',
      '', '| Checkpoint | Beat | Downbeat | Joint beat | Joint downbeat | Relational |','|---|---:|---:|---:|---:|---:|']
    tr=load('trajectory_summary.json')
    for name in ['O2']+[f'{a}_{s}' for a in 'ABC' for s in (50,100,150,200,250)]:
        m=tr.get(name,{}).get('means',{});get=lambda k:m.get(k,{}).get('mean')
        lines.append('| '+name+' | '+' | '.join(pct(get(k)) for k in ('beat_list_50','downbeat_list_50','joint_beat_50','joint_downbeat_50','relational_accuracy'))+' |')
    if (OUT/'full_summary.json').exists():
        full=load('full_summary.json')
        lines+=['','## Full development panels','','Canonical five-second row-mean quantized F50 and relational strict accuracy. The full summary also separates recording macro, pooled counts, continuous predictions against hash-verified unquantized crop annotations, and task/duration/corpus/formulation groups. Paired recording-bootstrap intervals are in `full_paired.json`.','',
          '| System | Beat | Downbeat | Joint beat | Joint downbeat | Relational |','|---|---:|---:|---:|---:|---:|']
        for name,z in full.items():
            groups=z['groups']
            def met(group,k):return groups.get(group,{}).get('metrics',{}).get(k,{}).get('row_mean')
            panel='panel_task:canonical5_official_features|'
            vals=[met(panel+'beat_list','beat_50_f1'),met(panel+'downbeat_list','downbeat_50_f1'),
                  met(panel+'joint_list','beat_50_f1'),met(panel+'joint_list','downbeat_50_f1'),met('panel:relational','accuracy')]
            lines.append('| '+name+' | '+' | '.join(map(pct,vals))+' |')
    gp=OUT/'gradient_alignment.jsonl'
    if gp.exists():
        rs=read(gp);by=collections.defaultdict(list)
        for r in rs:by[r['label']].append(r)
        lines+=['','## Gradient alignment','','Mean cosine and number of negatively aligned matched crops. All adapter components are combined here. Per-component norms, dots, clipping and pairs are in the raw JSONL. Each crop is one recording.','',
          '| Checkpoint | Joint/direct | Joint/intermediate | Joint/answer | Joint/combined | Intermediate/answer |','|---|---:|---:|---:|---:|---:|']
        for label,rows in by.items():
            vals=[]
            for key in ('joint_list|direct','joint_list|intermediate','joint_list|answer','joint_list|combined','intermediate|answer'):
                v=[r['components']['all']['pairs'][key]['cosine'] for r in rows]
                vals.append(f"{mean(v):+.3f} ({sum(x<0 for x in v)}/{len(v)})")
            lines.append('| '+label+' | '+' | '.join(vals)+' |')
    ip=OUT/'temporary_updates.jsonl'
    if ip.exists():
        rs=read(ip);base={r['label']:r['losses'] for r in rs if r['direction']=='none'}
        lines+=['','## Temporary functional interventions','',
          'Values are mean held-out loss changes from the no-update control. Negative is better. SGD is unpreconditioned; AdamW uses identical fresh zero moments and weight decay 0.01. The raw file includes clipped and unclipped variants. The paired recording-bootstrap intervals are in `diagnostic_summary.json`. The diagnostic uses deterministic adapter evaluation mode, so dropout and historical accumulated optimizer moments are not reproduced.','',
          '| Checkpoint | Update | Direction | Joint | Direct | Intermediate | Answer | Restored |','|---|---|---|---:|---:|---:|---:|---|']
        for r in rs:
            if r['direction'] not in ('sgd','adamw'):continue
            v=[mean([x[k]-y[k] for x,y in zip(r['losses'],base[r['label']])]) for k in ('joint_list','direct','intermediate','answer')]
            lines.append('| '+r['label']+' | '+r['task']+' | '+r['direction']+' | '+' | '.join(map(num,v))+' | '+str(r['restored'])+' |')
    cp=OUT/'causal_summary.json'
    if cp.exists():
        c=load('causal_summary.json')
        if 'evidence' in c:
            lines+=['','## Intermediate evidence interventions','','Continuous musical input is retained. Oracle and altered prefixes are diagnostic. Scores below are strict completed-answer accuracy.','',
              '| Checkpoint/condition | N | Accuracy | Correct intermediates | List F1 |','|---|---:|---:|---:|---:|']
            for k,v in c['evidence']['groups'].items():
                lines.append(f"| {k} | {v['n']} | {pct(v['accuracy'])} | {v['intermediates_correct']} | {num(v['intermediate_list_f1'])} |")
        if 'teacher_forced' in c:
            lines+=['','Teacher-forced development losses','']
            for k,v in c['teacher_forced'].items():lines.append(f"* {k}: intermediate {num(v['intermediate_loss'])}, answer {num(v['answer_loss'])}, n={v['n']}.")
        if 'prefix' in c:
            lines+=['','## Autoregressive prefixes','','The two fixed recordings cover 5 and 30 seconds. Only newly generated events after the cut are scored. Paired F50 differences versus the correct prefix and recovery metrics are in `causal_summary.json`. The small sample makes intervals descriptive.']
    rp=OUT/'representation_results.jsonl'
    if rp.exists():
        rs=read(rp);lines+=['','## Representation preservation','','Historical frame-aligned PCA-64 linear-probe methodology, with balanced ridge fitting on matched training crops. Fixed O2 probes and independently refitted probes are both evaluated. AP is frame-level with ±1-frame labels. Geometry is measured on sampled frames.','',
           '| Checkpoint | Representation | Beat AP refit | Beat AP fixed | Downbeat AP refit | Rank |','|---|---|---:|---:|---:|---:|']
        for r in rs:
            if r['mode']!='original' or r['representation'] not in ('R4','R7','R9'):continue
            m=r['matched_probe'];f=r['fixed_o2_probe']
            lines.append(f"| {r['label']} | {r['representation']} | {num(m['beat']['average_precision'])} | {num(f['beat']['average_precision'])} | {num(m['downbeat']['average_precision'])} | {num(r['geometry']['effective_rank'])} |")
        lines+=['','Stream ablation, donor, shuffle and time-only probe results are in `representation_results.jsonl`. The same controls on generated joint events and direct QA are in `representation_behavior.jsonl`. Linear-probe changes alone do not establish information loss.']
    lines+=['','## Reproduction and limitations','','See `research/retrieval-optimization-interference-audit/README.md` for commands, fixed budgets and data provenance. Metrics are development-only. Recording-clustered intervals use 2,000 resamples with fixed seeds. Raw predictions, candidate-independent annotation audits, gradient matrices and interventions are retained alongside the summaries. No new persistent training was performed.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
