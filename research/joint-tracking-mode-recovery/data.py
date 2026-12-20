"""Freeze the authorized matched 59-recording development panel."""
import hashlib,json
from pathlib import Path
BASE=Path('/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/research')
ART=Path('/disk3/jaehoon/BeatLLM-migration/artifacts/long_context_official')
OUT=Path('experiments/joint_tracking_mode_recovery')
JOINT=BASE/'continuation_optimizer_audit/predictions_full59/O2/step-000250'
STAND=BASE/'metrical_grounding/joint_capability_retention/intermediate_events/O2-250/step-000250'
NATIVE=BASE/'length_agnostic_temporal_grounding/native_predictions.jsonl'
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def write(p,rows):
    p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.jsonl').exists():return
    rows=[];sources={}
    native={(int(x['duration_s']),x['recording_id']):x for x in read(NATIVE)}
    for d in (5,10,20,30):
        jp=JOINT/f'{d}s_joint_list.jsonl';mp=ART/f'development_{d}s.jsonl'
        joint=read(jp);manifest={(r['recording_id'],int(r['start_frame']),r['task']):r for r in read(mp)}
        assert len(joint)==59
        sources[str(jp)]=sha(jp);sources[str(mp)]=sha(mp)
        for p in joint:
            rid=p['recording_id'];start=int(p['start_frame'])
            tasks={}
            for t in ('beat_list','downbeat_list','joint_list'):
                r=manifest[rid,start,t];assert r['split']=='development' and r['corpus'].lower()!='gtzan'
                assert r['feature_cache_sha256']==p['feature_cache_sha256']
                tasks[t]=r
            n=native[d,rid];assert int(n['start_frame'])==start
            rows.append({'id':f'{d}|{rid}','duration_s':d,'recording_id':rid,'rows':tasks,
                         'original':p,'native':n['viterbi']})
    assert len({r['recording_id'] for r in rows})==59 and len(rows)==236
    write(OUT/'manifest.jsonl',rows)
    (OUT/'freeze.json').write_text(json.dumps({'manifest_sha256':sha(OUT/'manifest.jsonl'),'sources':sources,
      'native_sha256':sha(NATIVE),'checkpoint_sha256':'36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d',
      'protocol':'59 matched development recordings at 5/10/20/30 s; no sealed data'},indent=2)+'\n')
    old={}
    for d in (5,30):
        for t in ('beat_list','downbeat_list'):
            path=STAND/f'{d}s_{t}.jsonl';sources[str(path)]=sha(path)
            for r in read(path):old[d,r['recording_id'],t]=r
    write(OUT/'historical_standalone.jsonl',[{'id':r['id'],'task':t,'prediction':old[r['duration_s'],r['recording_id'],t]}
      for r in rows for t in ('beat_list','downbeat_list') if (r['duration_s'],r['recording_id'],t) in old])
if __name__=='__main__':freeze()
