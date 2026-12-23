"""Freeze natural donor blocks using only projected feature counts and norms."""
from core import *
def main():
 panel=json.loads(PRO.read_text())['panel']
 zs={r['id']:loadproj(r) for r in panel}
 pool=[(r,j,len(zs[r['id']]['local'][j][2]),zs[r['id']]['norms'][j]) for r in panel for j in range(6)]
 plans={}
 for r in panel:
  z=zs[r['id']]
  for j in range(6):
   n=len(z['local'][j][2]);v=z['norms'][j]
   candidates=[(abs(math_log(norm/v)),hashlib.sha256((r['id']+str(j)+s['id']+str(k)).encode()).hexdigest(),s['id'],k)
      for s,k,count,norm in pool if s['id']!=r['id'] and count==n]
   if candidates:
    dist,_,sid,k=min(candidates);plans[r['id']+'|'+str(j)]=dict(id=sid,block=k,aux=n,norm_log_distance=dist)
   else:plans[r['id']+'|'+str(j)]=None
 write(D/'donors.json',dict(protocol=config(),rule='exact auxiliary token count, nearest mean projected norm, stable hash tie; independent recording; reanchor at destination',blocks=plans))
 print('donor blocks',sum(v is not None for v in plans.values()),'/',len(plans))
def math_log(x):
 import math
 return math.log(x)
if __name__=='__main__':main()
