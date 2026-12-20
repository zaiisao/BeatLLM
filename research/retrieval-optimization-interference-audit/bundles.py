"""Freeze same-crop training objectives and recording-disjoint development diagnostics."""
import hashlib,json
from pathlib import Path
from common import ROOT, OUT
from scripts.build_sis_manifests import load_crop_events,fmt_one,fmt_list
from beatllm.tasks import question_for
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def key(r):return hashlib.sha256(('bundle-20261220|'+str(r.get('example_id',r.get('recording_id')))).encode()).hexdigest()
def enrich(r):
    r=dict(r)
    if not r['feature_cache'].endswith('.npz'):r['feature_cache'] += '.npz'
    if 'target_frames' in r:
        beats=r['target_frames']; db=r.get('target_downbeat_frames') or []
    else: beats,db=load_crop_events(r['annotation_path'],int(r['start_frame']),float(r['duration_s']))
    r['beats']=beats;r['downbeats']=db
    return r
def main():
    dest=OUT/'bundles.json'
    if dest.exists():raise SystemExit('Frozen bundles already exist')
    train=read(ROOT/'experiments/structured_intermediate_supervision/manifests/train_arm_C.jsonl')
    train=[r for r in train if r['task'] in ('first_after','last_before','next_downbeat','previous_downbeat','nearest_downbeat') and r.get('downbeat_labels_available') and r['corpus'].lower()!='gtzan' and r['split']=='train']
    used=set(); selected=[]
    for dur in (5,10,20,30):
        for beat in (True,False):
            cand=[r for r in train if float(r['duration_s'])==dur and r['recording_id'] not in used and (r['task'] in ('first_after','last_before'))==beat]
            if not cand:continue
            r=min(cand,key=key); used.add(r['recording_id']);selected.append(enrich(r))
    dev=[]
    for x in read(OUT/'diagnostic.jsonl'):
        r=x['row']
        if x['panel']=='relational' and r['recording_id'] not in used and r['corpus'].lower()!='gtzan':
            dev.append(enrich(r))
    # one relational question per recording, fixed by hash
    dev=[min((r for r in dev if r['recording_id']==rec),key=key) for rec in sorted({r['recording_id'] for r in dev})]
    assert not used.intersection(r['recording_id'] for r in dev)
    dest.write_text(json.dumps({'update':selected,'evaluation':dev,'rule':'One beat and one downbeat relational crop per duration, distinct train recordings; one frozen development relational row per recording.'},indent=2)+'\n')
    print(len(selected),len(dev))
if __name__=='__main__':main()
