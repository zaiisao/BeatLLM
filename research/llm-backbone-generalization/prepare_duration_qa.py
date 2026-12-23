"""Append deterministic development QA panels without changing existing indices."""
import hashlib, json, collections
from pathlib import Path
D=Path('experiments/llm_backbone_generalization')
OFF=Path('/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official')
TEMPLATES={
 'first_after':'State the timestamp of the first beat following {t}s (two decimal places, or NONE).',
 'last_before':'What is the most recent beat occurring before {t} seconds? Return two decimals or NONE.',
 'next_downbeat':'After {t} seconds, when does the next downbeat occur? Return the timestamp to two decimals, or NONE.',
 'previous_downbeat':'State the timestamp of the last downbeat preceding {t}s (two decimal places, or NONE).',
 'nearest_downbeat':'Find the downbeat closest in time to {t} seconds, formatted to two decimal places (or NONE).',
 'beat_position':'What is the one-based position of the beat at {t} s within its complete bar? Answer an integer or INSUFFICIENT.'
}
def read(p):return [json.loads(x) for x in p.open() if x.strip()]
def main():
    dev=read(D/'dev.jsonl')
    if any(r['panel'].startswith('matchedqa') for r in dev):raise RuntimeError('QA already appended')
    joint=[e['row'] for e in dev if e['panel'] in ('matched5','matched10','matched20','matched30')
           and e['row']['task']=='joint_list']
    added=[]
    for dur in (5,10,20,30):
        official=read(OFF/f'development_{dur}s.jsonl')
        lookup={(r['recording_id'],int(r['start_frame']),r['task']):r for r in official}
        for base in sorted((r for r in joint if int(float(r['duration_s']))==dur),
                           key=lambda r:r['recording_id']):
            assert base['split']=='development' and base['corpus'].lower()!='gtzan'
            rid=base['recording_id'];start=int(base['start_frame'])
            for task in ('overall_tempo','beats_per_complete_bar'):
                old=lookup.get((rid,start,task))
                if old:
                    assert old['feature_cache_sha256']==base['feature_cache_sha256']
                    r=dict(base,task=task,question=old['question'],target_response=old['target_response'])
                    added.append(dict(panel='matchedqa'+str(dur),row=r))
            beats=sorted(set(map(int,base['target_frames'])))
            downs=sorted(set(map(int,base['target_downbeat_frames'])))
            if not beats or not base.get('downbeat_labels_available',True):continue
            h=int(hashlib.sha256(f'20261223|{rid}|{dur}'.encode()).hexdigest()[:16],16)
            # Fixed reference independent of target answer and model outputs.
            ref=round(dur*50*(.1+.8*((h%1000000)/1000000)))
            after=next((v for v in beats if v>ref),None)
            before=next((v for v in reversed(beats) if v<ref),None)
            nxt=next((v for v in downs if v>ref),None)
            prev=next((v for v in reversed(downs) if v<ref),None)
            near=min(downs,key=lambda v:(abs(v-ref),v)) if downs else None
            values=dict(first_after=after,last_before=before,next_downbeat=nxt,
                        previous_downbeat=prev,nearest_downbeat=near)
            for task,value in values.items():
                template=TEMPLATES[task]
                ans='NONE' if value is None else f'{value/50:.2f}'
                r=dict(base,task=task,question=template.format(t=f'{ref/50:.2f}'),
                       target_response=ans,reference_frame=ref,reference_template=template)
                added.append(dict(panel='matchedqa'+str(dur),row=r))
            bars=[[b for b in beats if l<=b<h] for l,h in zip(downs,downs[1:])]
            bars=[b for b in bars if b]
            if bars:
                bar=bars[len(bars)//2];j=len(bar)//2;ref=bar[j];template=TEMPLATES['beat_position']
                r=dict(base,task='beat_position',question=template.format(t=f'{ref/50:.2f}'),
                       target_response=str(j+1),reference_frame=ref,reference_template=template)
                added.append(dict(panel='matchedqa'+str(dur),row=r))
    for r in added:r['index']=len(dev);dev.append(r)
    (D/'dev.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in dev))
    p=D/'manifest_hashes.json';hashes=json.loads(p.read_text())
    hashes['development']=hashlib.sha256((D/'dev.jsonl').read_bytes()).hexdigest()
    hashes['counts']=dict(collections.Counter(r['panel'] for r in dev))
    hashes['duration_qa_note']='Appended without changing original indices or diagnostic subset.'
    p.write_text(json.dumps(hashes,indent=2)+'\n')
    print('appended',len(added),hashes['counts'])
if __name__=='__main__':main()
