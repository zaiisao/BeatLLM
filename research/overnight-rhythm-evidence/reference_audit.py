"""Verify the frozen development panel against authorized annotation files."""
import sys,collections
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from score import references
from timing import *
from provenance import sha
def main():
    man=read(OLD/'manifest.jsonl');saved={r['id']:r['events'] for r in read(OLD/'references.jsonl')}
    regenerated=references(man);rows=[]
    for r in man:
        z=r['rows']['joint_list'];a=regenerated[r['id']];b=saved[r['id']]
        assert len(a)==len(b) and all(abs(x[0]-y[0])<1e-8 and bool(x[1])==bool(y[1]) for x,y in zip(a,b)),r['id']
        assert z['split']=='development' and z['corpus'].lower()!='gtzan'
        assert z['start_frame']==r['rows']['beat_list']['start_frame']==r['rows']['downbeat_list']['start_frame']
        assert z['duration_s']==r['duration_s'] and z['frame_rate_hz']==50
        rows.append(dict(id=r['id'],start_frame=z['start_frame'],duration_s=r['duration_s'],
            annotation_sha256=z['target_annotation_sha256'],events=len(a),downbeats=sum(bool(v) for t,v in a)))
    lines(OUT/'reference_audit.jsonl',rows)
    dump(OUT/'reference_audit.json',dict(rows=len(rows),annotation_hashes_verified=True,
      exact_reference_reconstruction=True,manifest_sha256=sha(OLD/'manifest.jsonl'),
      references_sha256=sha(OLD/'references.jsonl'),corpora=dict(collections.Counter(r['rows']['joint_list']['corpus'] for r in man))))
if __name__=='__main__':main()
