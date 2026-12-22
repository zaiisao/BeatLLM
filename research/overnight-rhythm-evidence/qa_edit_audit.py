"""Measure marginal shifts and unchanged channels in the saved QA interventions."""
import sys,collections
from pathlib import Path
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from qstudy import edit,load_feature_cache
from probes import freeze
from latent import lookup
from timing import *
import numpy as np,torch
def main():
    torch.set_num_threads(2);lk=lookup();bs,ds,hit,db=lk
    by={r['id']:r for r in freeze()['dev']}
    raw=[r for r in read(OUT/'qa_raw.jsonl') if r['task']=='tempo'];out=[]
    for r in raw:
      cond=r['condition'];did=r['donor_id']
      if cond not in ('different_marginal','same_marginal','synthetic_different','synthetic_same','shuffle_subgrid','different_full'):continue
      f=load_feature_cache(by[r['id']]['feature_cache'],device='cpu')
      donor=load_feature_cache(by[did]['feature_cache'],device='cpu') if did else None
      e,checks=edit(f,cond,donor,lk,20261223+list(by).index(r['id']))
      x=f.streams['subgrid'];y=e.streams['subgrid'];mask=x.valid[0].bool()
      a=x.values[0,mask,:280].double().numpy();b=y.values[0,y.valid[0].bool(),:280].double().numpy()
      same=a.shape==b.shape and torch.equal(x.times_s,y.times_s) and torch.equal(x.valid,y.valid)
      z=dict(id=r['id'],condition=cond,donor_id=did,same_coordinates_and_mask=same)
      if same:
        for name,keys,n in [('tb',bs[:,0],4),('phi_b',bs[:,1],4),('td',ds[:,0],7),('phi_d',ds[:,1],7)]:
          one=np.eye(n)[keys-1];z[name+'_mean_abs_shift']=float(abs(a@one-b@one).mean())
        z.update(beat_mass_shift=float(abs(a[:,hit].sum(1)-b[:,hit].sum(1)).mean()),
            downbeat_mass_shift=float(abs(a[:,db].sum(1)-b[:,db].sum(1)).mean()),
            mass_error=float(abs(b.sum(1)-1).max()),
            hidden_max_change=float((x.values[0,mask,280:]-y.values[0,mask,280:]).abs().max()),
            other_stream_max_change=max(float((f.streams[n].values-e.streams[n].values).abs().max()) for n in ('transformer','grid')))
      out.append(z)
    lines(OUT/'qa_edit_audit.jsonl',out)
    z={}
    for cond in sorted({r['condition'] for r in out}):
      rs=[r for r in out if r['condition']==cond]
      z[cond]=dict(n=len(rs),same_coordinates=sum(r['same_coordinates_and_mask'] for r in rs))
      for k in rs[0]:
        v=[r[k] for r in rs if isinstance(r.get(k),float)]
        if v:z[cond][k]=statistics.mean(v)
    dump(OUT/'qa_edit_summary.json',z)
if __name__=='__main__':main()
