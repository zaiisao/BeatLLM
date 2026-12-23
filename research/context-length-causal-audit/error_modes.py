"""Descriptive timing, event count and metrical level error indicators."""
from analyze import *
def main():
 rows=[]
 for fam in ('primary','extended','standalone','duration','history','factorial'):
  path=D/(fam+'_raw.jsonl')
  if not path.exists():continue
  for r in read(path):
   rid=r['id'];c=r.get('condition','_'.join(str(r.get(k,'')) for k in ('adapter','scope','history')))
   j=r.get('block',0);cut=r.get('cut',2.5) if fam in ('history','factorial') else None
   local=c.startswith('D') and fam in ('primary','extended','standalone')
   lo=(cut if cut is not None else (0 if local else 5*j));hi=5 if local or cut is not None else lo+5
   gold=subset(rid,0 if cut is not None else j,local)
   gold=[(t,k) for t,k in gold if lo-EPS<=t<hi-EPS]
   task=r.get('task','joint_list')
   if task=='downbeat_list':gold=[(t,k) for t,k in gold if k=='DB']
   ev,_=parse_cont(r['generation']['text'],5 if local else 30,task,r['generation']['eos'])
   ev=[(t,k) for t,k in ev if lo-EPS<=t<hi-EPS]
   gt=[t for t,k in gold];pt=[t for t,k in ev];pairs=match(gt,pt,.05)
   dif=lambda ts:[b-a for a,b in zip(ts,ts[1:]) if b>a]
   a=dif(gt);b=dif(pt);ratio=statistics.median(b)/statistics.median(a) if a and b else None
   err=[(gt[i],(pt[k]-gt[i])*1000) for i,k in pairs]
   ordinary=sum(k=='B' for t,k in gold)
   rows.append(dict(family=fam,id=rid,condition=c,block=j,cut=cut,task=task,
    audio=r.get('audio'),duration=r.get('duration'),n_ref=len(gt),n_pred=len(pt),
    missing=len(gt)-len(pairs),inserted=len(pt)-len(pairs),
    wrong_type=sum(gold[i][1]!=ev[k][1] for i,k in pairs) if task=='joint_list' else None,
    duplicate=sum(0<=y-x<.05-EPS for x,y in zip(pt,pt[1:])),
    interval_ratio=ratio,half_rate=bool(ratio is not None and 1.6<ratio<2.4),
    double_rate=bool(ratio is not None and .4<ratio<.6),
    downbeat_only=bool(task=='joint_list' and ordinary and len(ev)>=4 and sum(k=='DB' for t,k in ev)/len(ev)>.9),
    signed_ms_early=avg([v for t,v in err if t<(lo+hi)/2]),
    signed_ms_late=avg([v for t,v in err if t>=(lo+hi)/2]),
    premature=bool(gt and (not pt or pt[-1]<gt[-1]-.15))))
 lines(D/'error_modes.jsonl',rows)
 groups=collections.defaultdict(list)
 for r in rows:groups[r['family'],r['condition'],r['task'],r['block'],r['cut'],r['audio'],r['duration']].append(r)
 out={}
 for k,rs in groups.items():
  out['|'.join('' if x is None else str(x) for x in k)]=dict(n=len(rs),**{m:sum(r[m] or 0 for r in rs) for m in ('missing','inserted','wrong_type','duplicate','half_rate','double_rate','downbeat_only','premature')},
   signed_ms_early=avg([r['signed_ms_early'] for r in rs]),signed_ms_late=avg([r['signed_ms_late'] for r in rs]))
 dump(D/'error_modes_summary.json',dict(groups=out,note='Rate flags use median inter-event interval ratios; heuristic indicators, not ground truth metrical classifications. Timing bias uses 50 ms matches only.'))
if __name__=='__main__':main()
