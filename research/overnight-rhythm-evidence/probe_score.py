"""Rescore saved held-out predictions with recording-clustered uncertainty."""
from timing import *
import numpy as np
def main():
    crop=read(OUT/'probe_crop_predictions.jsonl');frame=read(OUT/'probe_frame_predictions.jsonl')
    groups=collections.defaultdict(list)
    for r in crop:groups[r['rep'],r['target']].append(r)
    out={}
    for (rep,t),rs in groups.items():
      base={r['id']:r for r in groups['time',t]}
      err=lambda r:abs(r['prediction']-r['gold']) if t=='tempo' else float(r['prediction']!=r['gold'])
      z=dict(n=len(rs),mean_error=statistics.mean(map(err,rs)),
        improvement_vs_time=paired([err(base[r['id']])-err(r) for r in rs]))
      if t=='meter':
        gold=[r['gold'] for r in rs];pr=[r['prediction'] for r in rs]
        z.update(class_counts=dict(collections.Counter(gold)),
          balanced_accuracy=statistics.mean(statistics.mean(p==g for p,g in zip(pr,gold) if g==c) for c in set(gold)),
          always_four=statistics.mean(g==4 for g in gold),
          nonfour_accuracy=statistics.mean(p==g for p,g in zip(pr,gold) if g!=4) if any(g!=4 for g in gold) else None)
      out[rep+'|'+t]=z
    fg=collections.defaultdict(list)
    for r in frame:fg[r['rep'],r['target']].append(r)
    def error(r):
        p,g=r['prediction'],r['gold']
        if r['target']=='phase':
            d=np.arctan2(p[1],p[0])-np.arctan2(g[1],g[0])
            return float(abs(np.angle(np.exp(1j*d)))/(2*np.pi))
        return float(p!=g) if r['target']=='pos' else abs(p-g)
    rec={}
    for (rep,t),rs in fg.items():
      by=collections.defaultdict(list)
      for r in rs:by[r['id']].append(error(r))
      rec[rep,t]={i:statistics.mean(v) for i,v in by.items()}
    for (rep,t),v in rec.items():
      b=rec['time',t];ids=sorted(set(v)&set(b))
      z=dict(recordings=len(ids),recording_mean_error=statistics.mean(v.values()),
        improvement_vs_time=paired([b[i]-v[i] for i in ids]))
      if t=='pos':
        rs=fg[rep,t];classes=set(r['gold'] for r in rs)
        z.update(class_counts=dict(collections.Counter(r['gold'] for r in rs)),
          balanced_accuracy=statistics.mean(statistics.mean(r['prediction']==r['gold'] for r in rs if r['gold']==c) for c in classes))
      out[rep+'|'+t]=z
    dump(OUT/'probe_paired_summary.json',out)
if __name__=='__main__':main()
