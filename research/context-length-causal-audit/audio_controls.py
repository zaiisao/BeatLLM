"""Paired audio neutralization effects on the prespecified six recordings."""
from analyze import *
def main():
 rows=[r for r in read(D/'scored.jsonl') if r['family']=='history' and r['condition'] in ('C1','C2')]
 idx={(r['id'],r['cut'],r['condition'],r['audio']):r for r in rows}
 ids=sorted({r['id'] for r in rows if r['audio']=='zero'})
 out={}
 def val(i,cut,c,a,m):
  r=idx[i,cut,c,a]
  return r['token']['mean'] if m=='logp' else r['metrics'][m]['f']
 for cut in (1.,2.5,4.):
  for audio in ('zero','donor'):
   sel=[i for i in ids if all((i,cut,c,a) in idx for c in ('C1','C2') for a in ('actual',audio))]
   if not sel:continue
   for m in ('beat50','downbeat50','logp'):
    for c in ('C1','C2'):
     out[f'{cut}|{audio}|{c}|actual-minus-control|{m}']=paired([val(i,cut,c,'actual',m)-val(i,cut,c,audio,m) for i in sel])
    out[f'{cut}|{audio}|oracle-gain-interaction|{m}']=paired([
     (val(i,cut,'C2','actual',m)-val(i,cut,'C1','actual',m))-
     (val(i,cut,'C2',audio,m)-val(i,cut,'C1',audio,m)) for i in sel])
 dump(D/'audio_control_contrasts.json',out)
if __name__=='__main__':main()
