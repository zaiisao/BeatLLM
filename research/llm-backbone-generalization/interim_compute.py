"""Compute interim curves from immutable published checkpoint logs."""
import gzip
import json
import statistics
from pathlib import Path

D = Path('experiments/llm_backbone_generalization')
A = D / 'artifacts'


def main():
    training, stages = {}, {}
    for model in ('qwen9', 'qwen27', 'qwen4', 'mistral7'):
        paths = list(A.glob(model + '_train_*.jsonl.gz'))
        if not paths:
            continue
        latest = max(paths, key=lambda p: int(p.name.split('_train_')[1].split('.')[0]))
        with gzip.open(latest, 'rt') as f:
            rows = [json.loads(line) for line in f if line.strip()]
        assert [r['step'] for r in rows] == list(range(1, len(rows) + 1))
        gpus = 2 if model == 'qwen27' else 1
        elapsed = 0.0
        points = []
        by_step = {}
        for start in range(0, len(rows), 250):
            batch = rows[start:start + 250]
            elapsed += sum(r['seconds'] for r in batch)
            step = batch[-1]['step']
            point = dict(step=step, mean_loss=statistics.mean(r['loss'] for r in batch),
                         training_gpu_hours=elapsed * gpus / 3600,
                         target_tokens=sum(r['target_tokens'] for r in batch))
            points.append(point)
            by_step[step] = point
        training[model] = dict(source=latest.name, points=points)
        for summary in sorted(D.glob('stage_' + model + '_*_summary.json'), key=lambda p: int(p.name.split('_')[2])):
            step = int(summary.name.split('_')[2])
            if step not in by_step:
                continue
            joint = json.loads(summary.read_text())['canonical5_official_features|joint_list']
            metrics = joint['macro']
            stages.setdefault(model, []).append(dict(step=step, n=joint['n'],
                training_gpu_hours=by_step[step]['training_gpu_hours'],
                beat_f50=metrics['beat50'], downbeat_f50=metrics['downbeat50']))
    result = dict(note='Training update time only, multiplied by allocated GPU count; excludes loading, evaluation and discarded updates. Stage metrics use the fixed monitoring sample.',
                  training=training, stages=stages)
    (D / 'interim_compute.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Interim compute measurements', '', result['note'], '',
             '| Backbone | Update | GPU hours | Joint N | Beat F50 | Downbeat F50 |',
             '|---|---:|---:|---:|---:|---:|']
    for model, points in stages.items():
        for p in points:
            lines.append(f"| {model} | {p['step']} | {p['training_gpu_hours']:.3f} | {p['n']} | {100*p['beat_f50']:.2f} | {100*p['downbeat_f50']:.2f} |")
    (D / 'INTERIM_COMPUTE.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
