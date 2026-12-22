"""Quantify nearest-valid alignment used by raw-stream probes."""
import sys,collections
from pathlib import Path
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from probes import *
def main():
    man=freeze();rows=[];ix=np.linspace(0,499,FRAMES,dtype=int)/50
    for split in ('train','dev'):
      for r in man[split]:
        with np.load(r['feature_cache'],allow_pickle=False) as z:
          for stream in ('transformer','grid','subgrid'):
            ts=z[stream+'__times_s'][0];mask=z[stream+'__valid'][0].astype(bool) if stream+'__valid' in z else np.ones(len(ts),bool)
            ts=ts[mask];ds=np.min(abs(ix[:,None]-ts[None,:]),axis=1) if len(ts) else np.full(len(ix),np.nan)
            rows.append(dict(id=r['id'],split=split,stream=stream,distances_ms=(ds*1000).tolist() if len(ts) else [],
                sites=len(ix),valid_steps=len(ts)))
    lines(OUT/'probe_alignment.jsonl',rows)
    out={}
    for split in ('train','dev'):
      for stream in ('transformer','grid','subgrid'):
        v=[x for r in rows if r['split']==split and r['stream']==stream for x in r['distances_ms']]
        out[split+'|'+stream]=dict(n=len(v),median_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),
          within_20ms=float(np.mean(np.array(v)<=20.0001))) if v else None
    dump(OUT/'probe_alignment_summary.json',out)
if __name__=='__main__':main()
