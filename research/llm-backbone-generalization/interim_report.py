"""Render measured stage results until the full report is available."""
import json, subprocess, sys
from pathlib import Path
D=Path('experiments/llm_backbone_generalization')
def main():
    status=json.loads((D/'STATUS.json').read_text())
    if status['status']!='running':raise RuntimeError('Refusing to replace a final report')
    scripts=Path('research/llm-backbone-generalization')
    subprocess.run([sys.executable,str(scripts/'interim_compute.py')],check=True)
    subprocess.run([sys.executable,str(scripts/'task_curves.py'),'--published'],check=True)
    stages={}
    for p in sorted(D.glob('stage_*_summary.json')):
        _,model,step,_=p.stem.split('_')
        stages[model,int(step)]=json.loads(p.read_text())
    paired=json.loads((D/'stage_paired_comparisons.json').read_text())
    pct=lambda v:'—' if v is None else f'{100*v:.2f}'
    lines=['# BeatLLM backbone generalization and scaling','','## Interim measurements','',
      'These are fixed development monitoring samples, not full-panel results. '
      'The complete matched comparison and all seven conclusions remain pending. '
      'See STATUS.json and EXECUTION.md for resource allocation and interruptions.','',
      '| Backbone | Updates | Joint questions | Beat F50 | Downbeat F50 | Strict validity |',
      '|---|---:|---:|---:|---:|---:|']
    for (model,step),groups in sorted(stages.items()):
        z=groups.get('canonical5_official_features|joint_list')
        if z:
            m=z['macro']
            lines.append(f"| {model} | {step} | {z['n']} | {pct(m.get('beat50'))} | {pct(m.get('downbeat50'))} | {pct(m.get('valid'))} |")
    lines+=['','## Paired stage contrasts','',
            'Differences are percentage points, with recording bootstrap 95% intervals (20,000 draws). '
            'Small monitoring samples do not establish backbone superiority.','']
    for model,g in sorted(paired.items()):
        for k in ('canonical5_official_features|joint_list|beat50',
                  'canonical5_official_features|joint_list|downbeat50',
                  'matched30|joint_list|beat50','matched30|joint_list|downbeat50'):
            if k in g:
                z=g[k];lo,hi=z['ci95']
                lines.append(f"- {model}, {k}: {100*z['difference']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}], n={z['n_recordings']} recordings.")
    lines+=['','Full metrics, training costs and recommendations will be generated after all scheduled evaluations. '
       'See HISTORICAL_EVIDENCE.md, PROTOCOL.md, MODEL_INVENTORY.md and artifacts/ for provenance.']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    table=['# Interim monitoring tables','','Recording macro percentages. Full-panel results are pending.','',
      '| Backbone | Step | Panel | Task | N | Beat F20 / F50 / F70 | Downbeat F20 / F50 / F70 | Valid | QA within |',
      '|---|---:|---|---|---:|---|---|---:|---:|']
    for (model,step),groups in sorted(stages.items()):
        for key,z in sorted(groups.items()):
            panel,task=key.split('|');m=z['macro']
            def scores(k):
                return ' / '.join(pct(m.get(k+str(t))) for t in (20,50,70)) if k+'50' in m else '—'
            table.append(f"| {model} | {step} | {panel} | {task} | {z['n']} | {scores('beat')} | {scores('downbeat')} | {pct(m.get('valid'))} | {pct(m.get('qa_within'))} |")
    (D/'TABLES.md').write_text('\n'.join(table)+'\n')
if __name__=='__main__':main()
