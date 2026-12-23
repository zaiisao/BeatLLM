"""Summarize logged training loss by task and matched 250-example window.

Loss is per native target token. Across tokenizers it is not directly comparable.
The source logs must contain contiguous updates in the common manifest order.
"""
import argparse
import collections
import gzip
import json
import statistics
from pathlib import Path
ROOT = Path('/tmp/beatllm-backbone-study')

D = Path('experiments/llm_backbone_generalization')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--published", action="store_true", help="Read archived checkpoint logs only")
    args = parser.parse_args()
    models = {}
    reference = []
    for name in ('qwen9', 'qwen27', 'qwen4', 'mistral7'):
        path = ROOT / 'logs' / ('train_' + name + '.jsonl')
        if args.published:
            archives = list((D / 'artifacts').glob(name + '_train_*.jsonl.gz'))
            if not archives:
                continue
            path = max(archives, key=lambda p: int(p.name.split('_train_')[1].split('.')[0]))
            opener = gzip.open
        else:
            if not path.exists():
                continue
            opener = open
        with opener(path, 'rt') as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if not rows:
            continue
        assert [r['step'] for r in rows] == list(range(1, len(rows) + 1))
        keys = [(r['recording_id'], r['task'], r['duration_s']) for r in rows]
        n = min(len(reference), len(keys))
        assert reference[:n] == keys[:n], name + ': example order differs'
        if len(keys) > len(reference):
            reference = keys
        groups = collections.defaultdict(list)
        for r in rows:
            groups[((r['step'] - 1) // 250, r['task'])].append(r)
        models[name] = [
            dict(source=path.name, first_step=250 * window + 1, last_step=min(250 * (window + 1), len(rows)),
                 task=task, examples=len(rs), target_tokens=sum(r['target_tokens'] for r in rs),
                 mean_example_loss=statistics.mean(r['loss'] for r in rs))
            for (window, task), rs in sorted(groups.items())
        ]
    result = dict(note='Mean of logged per-example native token losses; compare within a backbone. '
                  'Partial final windows may have unequal exposure. Recording/task/duration order checked.',
                  models=models)
    (D / 'task_learning_curves.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
