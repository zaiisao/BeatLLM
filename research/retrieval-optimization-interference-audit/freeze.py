"""Freeze diagnostic rows using metadata only, before evaluating checkpoints."""
import hashlib
import json
from pathlib import Path

ROOT = Path('/disk3/jaehoon/BeatLLM-paper-release')
OUT = Path('experiments/retrieval_optimization_interference_audit')
TRACK = Path('/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official')
REL = ROOT / 'experiments/qc_retrieval/manifests/eval_relational.jsonl'

def read(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]

def key(s):
    return hashlib.sha256(('interference-audit-20261220|' + str(s)).encode()).hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / 'diagnostic.jsonl'
    if dest.exists():
        raise SystemExit('Frozen panel exists; remove only to deliberately start a new audit')
    rel = read(REL)
    used = set()
    selected = []
    corpora = ['asap', 'ballroom', 'guitarset', 'candombe']
    for duration, corpus in zip([5, 10, 20, 30], corpora):
        tracking = read(TRACK / f'development_{duration}s.jsonl')
        rr = [r for r in rel if r['duration_s'] == duration]
        common = {r['recording_id'] for r in tracking if r['corpus'] == corpus} & {
            r['recording_id'] for r in rr if r['corpus'] == corpus}
        choices = sorted(common - used, key=key)
        if not choices:
            raise ValueError(f'No common recording for {duration}/{corpus}')
        recording = choices[0]
        used.add(recording)
        for panel, rows in [('tracking', tracking), ('relational', rr)]:
            by_task = {}
            for r in rows:
                if r['recording_id'] == recording and r['split'] == 'development' and r['corpus'] != 'gtzan':
                    by_task.setdefault(r['task'], []).append(r)
            for task, candidates in sorted(by_task.items()):
                r = min(candidates, key=lambda r: key(json.dumps(r, sort_keys=True)))
                selected.append({'panel': panel, 'row': r})
    dest.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in selected))
    (OUT / 'freeze.json').write_text(json.dumps({
        'rule': 'One common recording per duration, assigned corpus ASAP/Ballroom/GuitarSet/Candombe; minimum salted SHA256, distinct recordings. One row per task by salted hash.',
        'rows': len(selected), 'recordings': len(used),
        'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
        'source_rel_sha256': hashlib.sha256(REL.read_bytes()).hexdigest(),
        'tracking_sources': {str(d): hashlib.sha256((TRACK / f'development_{d}s.jsonl').read_bytes()).hexdigest() for d in [5,10,20,30]}
    }, indent=2) + '\n')

if __name__ == '__main__':
    main()
