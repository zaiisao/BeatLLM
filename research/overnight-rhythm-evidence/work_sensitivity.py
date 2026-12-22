"""Approximate composition clustering for ASAP filenames where no work ID exists."""
from timing import *
import numpy as np
def cluster_ci(values,keys):
    groups=collections.defaultdict(list)
    for v,k in zip(values,keys):groups[k].append(v)
    sums=np.array([sum(v) for v in groups.values()]);ns=np.array([len(v) for v in groups.values()])
    ix=np.random.default_rng(20261223).integers(0,len(ns),(20000,len(ns)))
    draws=sums[ix].sum(1)/ns[ix].sum(1)
    return dict(recordings=len(values),clusters=len(ns),difference=float(np.mean(values)),
       ci95=np.quantile(draws,[.025,.975]).tolist())
def main():
    man={r['id']:r for r in read(OLD/'manifest.jsonl')}
    rs=read(OUT/'tracking_recordings.jsonl');idx={(r['id'],r['method']):r for r in rs}
    out={}
    for d in (10,20,30):
      for a,b in [('B','fresh'),('B','A_local')]:
        ps=[(r,idx[r['id'],b]) for r in rs if r['duration_s']==d and r['method']==a and (r['id'],b) in idx]
        if not ps:continue
        for scope,sub in [('all',ps),('ASAP',[(x,y) for x,y in ps if x['corpus'].lower()=='asap'])]:
          if not sub:continue
          keys=[]
          for x,y in sub:
            rid=man[x['id']]['recording_id']
            keys.append(rid.rsplit('_',1)[0] if x['corpus'].lower()=='asap' else rid)
          out[f'{d}|{a}-{b}|{scope}']={k:cluster_ci([x['continuous'][k]['f']-y['continuous'][k]['f'] for x,y in sub],keys)
             for k in ('beat50','downbeat50')}
    dump(OUT/'work_sensitivity.json',dict(results=out,note='No explicit work IDs. Exploratory ASAP proxy removes final performer suffix; other corpora remain recording clusters.'))
if __name__=='__main__':main()
