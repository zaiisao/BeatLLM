"""Compare visible context lengths at a fixed opening target."""
from analyze import *
def main():
 idx={}
 for r in read(D/'scored.jsonl'):
  if r['task']!='joint_list' or r['block']!=0:continue
  if r['family']=='primary' and r['condition'] in ('B4','B6'):
   idx[30 if r['condition']=='B4' else 5,r['id']]=r
  if r['family']=='duration' and r['condition']=='B4':idx[r['duration'],r['id']]=r
 ids=sorted({i for _,i in idx});out={}
 for a,b in [(10,5),(20,5),(30,5),(20,10),(30,10),(30,20)]:
  x={i:idx[a,i] for i in ids if (a,i) in idx};y={i:idx[b,i] for i in ids if (b,i) in idx}
  z=contrast(x,y)
  if z:out[f'{a}s-minus-{b}s']=z
 dump(D/'duration_contrasts.json',out)
if __name__=='__main__':main()
