"""Recover unquantized crop-relative annotations for authorized development crops only."""
import json
from pathlib import Path
from common import OUT,sha
from bundles import read
ROOT_ANN=Path('/disk3/jaehoon/BeatLLM-migration/checkout/external/beat-this-annotations')
def main():
    rows=[e['row'] for e in read(OUT/'full_manifest.jsonl') if e['row']['task'] in ('beat_list','downbeat_list','joint_list')]
    out={};cache={};missing=[]
    for r in rows:
        assert r['split']=='development' and r['corpus'].lower()!='gtzan'
        rec=r['recording_id'];start=int(r['start_frame']);dur=float(r['duration_s']);key=(rec,start,dur)
        if key in out:continue
        corpus,name=rec.split('/',1);path=ROOT_ANN/corpus/'annotations/beats'/(name+'.beats')
        if not path.exists():missing.append({'key':key,'reason':'missing annotation'});continue
        if path not in cache:
            h=sha(path);events=[]
            for line in path.read_text().splitlines():
                parts=line.strip().split()
                if parts:events.append((float(parts[0]),len(parts)>1 and int(float(parts[1]))==1))
            cache[path]=(h,events)
        h,events=cache[path]
        if r.get('target_annotation_sha256') and h!=r['target_annotation_sha256']:
            missing.append({'key':key,'reason':'annotation hash mismatch','actual':h});continue
        t0=start/50
        inside=[(t-t0,db) for t,db in events if t0-1e-6<=t<t0+dur-1e-6 and 0<=round((t-t0)*50)<round(dur*50)]
        out[key]={'recording_id':rec,'start_frame':start,'duration_s':dur,'annotation_path':str(path),'sha256':h,
                  'beats_s':[t for t,db in inside],'downbeats_s':[t for t,db in inside if db]}
    (OUT/'continuous_references.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in out.values()))
    (OUT/'continuous_reference_inventory.json').write_text(json.dumps({'crops':len(out),'missing':missing,'annotations':len(cache)},indent=2)+'\n')
if __name__=='__main__':main()
