"""Freeze feature-only donor assignments before generating any QA answers."""
import sys,json,dataclasses,collections
from pathlib import Path
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from probes import *
from latent import lookup,features
from timing import f1
from scipy.signal import find_peaks
from beatllm.encoders.base import FeatureStream
def descriptor(r,lk):
    f=features(r['feature_cache'],lk)
    ts=f['t'][f['beat']>0.5]  # upstream threshold on sparse candidate frames
    bpm=60/np.median(np.diff(ts)) if len(ts)>=3 else None
    # Meter from joint posterior weighted by beat-hit probability.
    mass=(f['td']*f['beat'][:,None]).sum(0)
    return dict(times=ts.tolist(),bpm=float(bpm) if bpm else None,meter=int(mass.argmax()+1))
def main():
    path=OUT/'qa_plan.json'
    if path.exists():return
    man=freeze();lk=lookup();desc={r['id']:descriptor(r,lk) for r in man['dev']}
    plan=[]
    for r in man['dev'][:12]:
        a=desc[r['id']];candidates={'same':[],'different':[]};rejected=0
        for z in man['dev']:
            if z['id']==r['id']:continue
            b=desc[z['id']]
            if a['bpm'] is None or b['bpm'] is None:rejected+=1;continue
            dt=abs(a['bpm']-b['bpm']);sim=f1(a['times'],b['times'],.07)
            if dt>10 or sim<.5:rejected+=1;continue
            typ='same' if a['meter']==b['meter'] else 'different'
            candidates[typ].append((-sim,dt,z['id']))
        donors={k:(sorted(v)[0][2] if v else None) for k,v in candidates.items()}
        plan.append(dict(id=r['id'],donors=donors,eligible_counts={k:len(v) for k,v in candidates.items()},
            rejected=rejected,descriptor=a))
    dump(path,dict(rule='First 12 frozen dev probe rows; feature-only subgrid threshold 0.5 on valid candidate frames, >=0.50 F70 and <=10 BPM difference; rank by F70 then BPM then ID. Same/different predicted meter, no human targets used.',
      prompts={'tempo':'What is the overall tempo in BPM? Give one decimal place or INSUFFICIENT.',
      'bars':'For each complete bar fully inside this excerpt, list its number of annotated beats in chronological order. A complete bar lies between consecutive downbeats in the excerpt. Return only the counts, or NONE if there are no complete bars.'},
      conditions=['actual','different_full','different_marginal','same_marginal','shuffle_subgrid','zero_music'],
      manifest_sha256=sha(OUT/'probe_manifest.json'),recipients=plan))
if __name__=='__main__':main()
