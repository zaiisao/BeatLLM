"""Freeze development-only manifests and diagnostic sampling before evaluation."""
import collections, hashlib, json, random
from pathlib import Path
D=Path('experiments/llm_backbone_generalization')
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def write(p,rs):p.write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rs))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    source=Path('experiments/retrieval_optimization_interference_audit/full_manifest.jsonl')
    rows=[dict(panel=x['panel'],row=x['row']) for x in read(source)
          if x['panel'] in ('canonical5_official_features','relational')]
    for e in read('experiments/joint_tracking_mode_recovery/manifest.jsonl'):
        for task,r in sorted(e['rows'].items()):
            rows.append(dict(panel='matched'+str(int(e['duration_s'])),row=r))
    assert all(r['row']['split']=='development' and r['row']['corpus'].lower()!='gtzan' for r in rows)
    meter=Path('/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/research/metrical_grounding/dev_meter_panel.jsonl')
    for r in read(meter):
        r=dict(r,task='beats_per_complete_bar',question=r['question_bpc'],target_response=r['target_bpc'])
        rows.append(dict(panel='meter96',row=r))
        beats=r['target_frames'];downs=r['target_downbeat_frames']
        bars=[(l,h,[v for v in beats if l<=v<h]) for l,h in zip(downs,downs[1:])]
        bars=[b for b in bars if b[2]]
        if bars:
            l,h,bb=bars[len(bars)//2];j=len(bb)//2; t=bb[j]/50
            q=f'What is the one-based position of the beat at {t:.2f} s within its complete bar? Answer an integer or INSUFFICIENT.'
            phase=dict(r,task='beat_position',question=q,target_response=str(j+1))
            rows.append(dict(panel='phase96',row=phase))
    for i,r in enumerate(rows):r['index']=i
    write(D/'dev.jsonl',rows)
    # One fixed sample per task and panel, selected without model outputs.
    groups=collections.defaultdict(list)
    for e in rows:groups[e['panel'],e['row']['task']].append(e['index'])
    rng=random.Random(20261223)
    ids=sorted(i for k,v in sorted(groups.items()) for i in rng.sample(v,min(8,len(v))))
    (D/'diagnostic_ids.json').write_text(json.dumps(ids,indent=2)+'\n')
    (D/'manifest_hashes.json').write_text(json.dumps(dict(train=sha(D/'train.jsonl'),
      development=sha(D/'dev.jsonl'),diagnostic=sha(D/'diagnostic_ids.json'),
      source=sha(source),counts=dict(collections.Counter(x['panel'] for x in rows))),indent=2)+'\n')
if __name__=='__main__':main()
