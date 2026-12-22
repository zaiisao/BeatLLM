"""Summarize posterior support, class balance and context stability by recording."""
from timing import *
def main():
    rs=read(OUT/'latent_recordings.jsonl');st=read(OUT/'latent_stability.jsonl');out={}
    for d in (5,10,20,30):
      g=[r for r in rs if r['duration_s']==d]
      z=dict(n=len(g),valid_fraction=sum(r['valid_subgrid_frames'] for r in g)/sum(r['total_frames'] for r in g),
       mean_marginal_entropy={k:statistics.mean(r['marginal_entropy'][k] for r in g if r['marginal_entropy'][k] is not None)
           for k in ('tb','pb','td','pd')})
      for task in ('meter','position'):
        gold=[x for r in g for x in r[task+'_gold']];pred=[x for r in g for x in r[task+'_pred']]
        z[task]=dict(n=len(gold),counts=dict(collections.Counter(gold)),accuracy=sum(x==y for x,y in zip(gold,pred))/len(gold),
          balanced_accuracy=statistics.mean(statistics.mean(p==y for p,y in zip(pred,gold) if y==c) for c in set(gold)))
      out[str(d)]=z
    stability={}
    for d in (10,20,30):
      g=[r for r in st if r['id'].startswith(str(d)+'|') and r['status']=='ok']
      stability[str(d)]=dict(n=len(g),shared=sum(r['shared'] for r in g),short_valid=sum(r['short_valid'] for r in g))
      for k in ('beat','db','tb','pb','td','pd'):
        v=[r[k+'_mae'] for r in g if r[k+'_mae'] is not None]
        stability[str(d)][k+'_mae']=statistics.mean(v) if v else None
    dump(OUT/'latent_extra_summary.json',dict(durations=out,short_vs_long=stability))
if __name__=='__main__':main()
