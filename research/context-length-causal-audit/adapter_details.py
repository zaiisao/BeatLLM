"""Quantify equivalence of blocked adapter paths and geometry versus tracking."""
from representations import *
from timing import dump,lines
OUT=D
avg=lambda v:mean(v) if v else None
def main():
 torch.set_num_threads(2)
 out=[]
 for r in PANEL:
  z=proj(r['id'])
  if not z['extra']:continue
  for j in range(6):
   for a,b in [('D2','D0'),('D3','D1'),('D3','D2')]:
    choices={'D0':z['local'][j],'D1':z['globalp'][j],**{k:v[j] for k,v in z['extra'].items()}}
    x,y=choices[a],choices[b]
    aligned=x[3].shape==y[3].shape and torch.allclose(x[3],y[3],atol=1e-5,rtol=0)
    out.append(dict(id=r['id'],block=j,contrast=a+'-'+b,frame=geom(x[0],y[0]),
      auxiliary=geom(x[2],y[2]) if aligned else dict(aligned=False)))
 lines(OUT/'adapter_contracts.jsonl',out)
 d={}
 for c in sorted({r['contrast'] for r in out}):
  rs=[r for r in out if r['contrast']==c]
  d[c]={k:dict(n=sum(r[k].get('aligned',False) for r in rs),
    mean_cosine=avg([r[k].get('cosine') for r in rs]),mean_mae=avg([r[k].get('mae') for r in rs]),
    max_abs=max((r[k].get('max',0) for r in rs),default=0),
    exact=sum(r[k].get('exact',False) for r in rs)) for k in ('frame','auxiliary')}
 dump(OUT/'adapter_contracts.json',d)
if __name__=='__main__':main()
