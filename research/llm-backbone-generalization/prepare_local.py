"""Derive five-second training examples using historical task semantics and parent ET caches."""
import collections, hashlib, importlib.util, json, math, random, statistics
from pathlib import Path
D=Path('experiments/llm_backbone_generalization')
SRC=Path('/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/research/phase3_relational/prepare.py')
spec=importlib.util.spec_from_file_location('historical_tasks',SRC)
historical=importlib.util.module_from_spec(spec);spec.loader.exec_module(historical)
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def key(s):return int(hashlib.sha256(s.encode()).hexdigest()[:16],16)
def choose(row,offset,ann):
    start=int(row['start_frame'])+offset*50
    beats=[];downs=[]
    for t,db in ann:
        frame=math.floor((t-start/50)*50+.5)
        if start/50<=t<(start+250)/50 and 0<=frame<250:
            beats.append(frame)
            if db:downs.append(frame)
    beats=sorted(set(beats));downs=sorted(set(downs))
    task=row['task']
    if not beats:return None
    fmt=lambda xs:', '.join(f'{x/50:.2f}' for x in xs) or 'NONE'
    if task=='beat_list':return row['question'],fmt(beats)
    if task=='downbeat_list':return row['question'],fmt(downs)
    if task=='joint_list':return row['question'],'\n'.join(f"{x/50:.2f}: {'DB' if x in set(downs) else 'B'}" for x in beats)
    if task=='overall_tempo':
        v=historical.med_bpm(beats)
        return (row['question'],f'{v:.1f}') if v else None
    if task=='beats_per_complete_bar':
        if len(downs)<2:return None
        return row['question'],', '.join(str(sum(l<=x<h for x in beats)) for l,h in zip(downs,downs[1:]))
    if task=='count_beats_and_downbeats':
        return "In [0.50, 4.50) s, return counts as 'beats=N; downbeats=M'.",f"beats={sum(25<=x<225 for x in beats)}; downbeats={sum(25<=x<225 for x in downs)}"
    if task=='last_before_is_downbeat':
        t=249;v=next((x for x in reversed(beats) if x<t),None)
        ans='NONE' if v is None else f"{v/50:.2f} {'YES' if v in downs else 'NO'}"
        return f'Find the most recent beat before {t/50:.2f} seconds and label its downbeat status, or NONE.',ans
    crop=dict(split='train',recording_id=row['recording_id'],start_frame=start,
              corpus=row['corpus'],feature_cache=row['feature_cache'],
              target_frames=beats,target_downbeat_frames=downs)
    candidates=[x for x in historical.candidates(crop) if x['task_family']==task]
    if not candidates:return None
    pick=candidates[key(row['example_id'])%len(candidates)]
    return pick['question'],pick['target_response']
def main():
    source=read(D/'source_train.jsonl');cache={};fallback=0;out=[]
    short=collections.defaultdict(list)
    for r in source:
        if r['duration_s']==5:short[r['task']].append(r)
    for r in source:
        assert r['split']=='train' and r['corpus'].lower()!='gtzan'
        parent=int(r['duration_s']);offset=0
        if parent==5:q,ans=r['question'],r['target_response']
        else:
            path=r['annotation_path']
            if path not in cache:
                assert digest(path)==r['annotation_sha256']
                cache[path]=[(float(z[0]),len(z)>1 and int(float(z[1]))==1)
                             for line in Path(path).read_text().splitlines() if (z:=line.split())]
            offsets=list(range(0,parent-4,5))
            random.Random(key(r['example_id'])).shuffle(offsets)
            result=None
            for offset in offsets:
                result=choose(r,offset,cache[path])
                if result is not None:break
            if result is None:
                pool=short[r['task']]
                if not pool:raise RuntimeError('no short fallback for '+r['task'])
                base=pool[key(r['example_id'])%len(pool)]
                q,ans=base['question'],base['target_response'];fallback+=1
                out.append(dict(base,source_example_id=r['example_id'],parent_example_id=base['example_id'],
                                window_start_s=0,source_duration_s=5,local_fallback=True))
                continue
            q,ans=result
        out.append(dict(r,question=q,target_response=ans,duration_s=5.,crop_duration_s=5.,
                        parent_example_id=r['example_id'],source_duration_s=parent,
                        window_start_s=offset,start_frame=int(r['start_frame'])+offset*50,
                        start_s=float(r['start_s'])+offset,feature_context_scope='parent_encoded_then_local'))
    dest=D/'train.jsonl'
    dest.write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in out))
    print('rows',len(out),'fallback',fallback,'sha256',digest(dest),flush=True)
if __name__=='__main__':main()
