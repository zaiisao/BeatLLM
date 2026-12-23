"""Exploratory association between adapter displacement and matched tracking."""
from analyze import *
def correlation(x,y):
 x=np.asarray(x);y=np.asarray(y)
 if len(x)<4 or not np.std(x) or not np.std(y):return None
 v=float(np.corrcoef(x,y)[0,1]);rng=np.random.default_rng(20261223)
 ix=rng.integers(0,len(x),(20000,len(x)));a=x[ix];b=y[ix]
 a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
 den=np.sqrt((a*a).sum(1)*(b*b).sum(1));good=den>0
 return dict(pearson=v,ci95=np.quantile((a*b).sum(1)[good]/den[good],[.025,.975]).tolist())
def main():
 geom={(r['id'],r['block'],r['contrast']):r for r in read(D/'adapter_contracts.jsonl')}
 geo={(r['id'],r['block'],r['condition']):r for r in read(D/'geometry.jsonl')}
 scores={}
 for r in read(D/'scored.jsonl'):
  if r['family'] not in ('primary','extended') or r['task']!='joint_list' or not r['condition'].startswith('D'):continue
  scores[r['id'],r['block'],r['condition']]=r
 out={}
 for a,b in [('D1','D0'),('D2','D0'),('D3','D1'),('D3','D2')]:
  vals=collections.defaultdict(list)
  for (rid,j,c),r in scores.items():
   if c!=a or (rid,j,b) not in scores:continue
   if (rid,j,a+'-'+b) in geom:parts=geom[rid,j,a+'-'+b]['frame'];parts={'frame':parts}
   elif b=='D0' and (rid,j,a) in geo:parts=geo[rid,j,a]['parts']
   else:continue
   delta={k:r['metrics'][k]['f']-scores[rid,j,b]['metrics'][k]['f'] for k in ('beat50','downbeat50')}
   for part,v in parts.items():
    if 'mae' not in v:continue
    for metric,d in delta.items():vals[part+'|'+metric,rid].append((v['mae'],d))
  for part in sorted({k[0] for k in vals}):
   grouped=[v for (k,rid),v in vals.items() if k==part]
   xx=[avg([x for x,y in v]) for v in grouped];yy=[avg([y for x,y in v]) for v in grouped]
   out[a+'-'+b+'|'+part]=dict(recordings=len(grouped),association=correlation(xx,yy))
 dump(D/'geometry_tracking.json',dict(results=out,note='Exploratory recording-level association; block differences are averaged within recording. Geometry does not establish information loss.'))
if __name__=='__main__':main()
