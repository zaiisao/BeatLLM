"""Consistency, corpus sensitivity, interactions and output order diagnostics."""
from analyze import *
def events(row,d=30):
 return parse_cont(row['generation']['text'],d,row.get('task','joint_list'),row['generation']['eos'])[0]
def cluster(v,labels):
 by=collections.defaultdict(list)
 for x,k in zip(v,labels):by[k].append(x)
 sums=np.array([sum(x) for x in by.values()]);ns=np.array([len(x) for x in by.values()])
 ix=np.random.default_rng(20261223).integers(0,len(ns),(20000,len(ns)))
 return dict(n=len(v),clusters=len(ns),difference=avg(v),ci95=np.quantile(sums[ix].sum(1)/ns[ix].sum(1),[.025,.975]).tolist())
def main():
 panel={r['id']:r for r in json.loads((D/'protocol.json').read_text())['panel']}
 scores=read(D/'scored.jsonl')
 idx={(r['family'],r['condition'],r['id']):r for r in scores if r['block']==0 and r['task']=='joint_list' and r['cut'] is None and r['offset'] is None}
 strata={}
 for fam,a,b,dur in [('primary','B4','B3',None),('primary','B4','B6',None),('primary','D1','D0',None)]:
  ids=[i for i in panel if (fam,a,i) in idx and (fam,b,i) in idx]
  for metric in ('beat50','downbeat50'):
   vals={i:idx[fam,a,i]['metrics'][metric]['f']-idx[fam,b,i]['metrics'][metric]['f'] for i in ids}
   scopes={'all':ids,'asap':[i for i in ids if panel[i]['corpus']=='asap'],
     'non_asap':[i for i in ids if panel[i]['corpus']!='asap']}
   for c in sorted({panel[i]['corpus'] for i in ids}):
    scopes['corpus:'+c]=[i for i in ids if panel[i]['corpus']==c]
    scopes['without:'+c]=[i for i in ids if panel[i]['corpus']!=c]
   for name,sel in scopes.items():
    if not sel:continue
    strata[f'{a}-{b}|{metric}|{name}']=paired([vals[i] for i in sel])
   labels=[panel[i]['recording_id'].rsplit('_',1)[0] if panel[i]['corpus']=='asap' else panel[i]['recording_id'] for i in ids]
   strata[f'{a}-{b}|{metric}|work_proxy']=cluster([vals[i] for i in ids],labels)
 dump(D/'strata.json',dict(results=strata,note='ASAP filename prefix is a composition proxy. Other recordings form individual clusters. Small corpus strata are exploratory.'))
 primary={(r['id'],r['condition']):r for r in read(D/'primary_raw.jsonl')}
 stand={(r['id'],r['condition'],r['task']):r for r in read(D/'standalone_raw.jsonl')}
 cons=[]
 for (rid,c),joint in primary.items():
  if (rid,c,'beat_list') not in stand or (rid,c,'downbeat_list') not in stand:continue
  dur=5 if c.startswith('D') else 30
  je=[(t,k) for t,k in events(joint,dur) if 0<=t<5]
  be=[t for t,k in events(stand[rid,c,'beat_list'],dur) if 0<=t<5]
  de=[t for t,k in events(stand[rid,c,'downbeat_list'],dur) if 0<=t<5]
  jb=[t for t,k in je];jd=[t for t,k in je if k=='DB']
  contain=match(be,de,.05)
  f=lambda a,b:2*len(match(a,b,.05))/(len(a)+len(b)) if a or b else 1.
  cons.append(dict(id=rid,condition=c,beat_agreement=f(jb,be),downbeat_agreement=f(jd,de),
    standalone_db_without_beat=len(de)-len(contain),standalone_beat_count=len(be),standalone_db_count=len(de),
    joint_beat_count=len(jb),joint_db_count=len(jd)))
 lines(D/'consistency.jsonl',cons)
 csum={}
 for c in sorted({r['condition'] for r in cons}):
  rs=[r for r in cons if r['condition']==c]
  csum[c]=dict(n=len(rs),beat_agreement=avg([r['beat_agreement'] for r in rs]),downbeat_agreement=avg([r['downbeat_agreement'] for r in rs]),
   standalone_db_without_beat=sum(r['standalone_db_without_beat'] for r in rs))
 dump(D/'consistency_summary.json',csum)
 # Event ordinal bins show error after earlier output, without treating events as independent samples.
 order=[]
 for family in ('primary','extended','history','factorial','full_history'):
  path=D/(family+'_raw.jsonl')
  if not path.exists():continue
  for r in read(path):
   if family=='full_history' and r['condition']=='C0':continue
   rid=r['id'];c=r.get('condition','factorial');j=r.get('block',0);cut=r.get('cut')
   local=c.startswith('D') and family in ('primary','extended')
   if family in ('history','factorial','full_history'):
    cut=cut or 2.5
    g=[(t,k) for t,k in (G[rid] if family=='full_history' else subset(rid,0)) if t>=cut]
    dur=30;lo=cut;hi=30 if family=='full_history' else 5
   else:
    g=subset(rid,j,local);dur=5 if local else 30;lo=0 if local else 5*j;hi=lo+5
   ev=[(t,k) for t,k in events(r,dur) if lo-EPS<=t<hi-EPS]
   ps=match([t for t,k in g],[t for t,k in ev],.05)
   gi={i for i,j in ps};pi={j for i,j in ps}
   bins=[dict(n=0,missing=0,wrong_type=0,abs_error_ms=0.) for _ in range(4)]
   pmap=dict(ps)
   for i,(t,k) in enumerate(g):
    n=min(i,3) if family in ('history','factorial','full_history') else min(3,int(4*i/max(1,len(g))))
    z=bins[n];z['n']+=1;z['missing']+=i not in gi
    if i in pmap:
     tt,kk=ev[pmap[i]];z['wrong_type']+=k!=kk;z['abs_error_ms']+=abs(tt-t)*1000
   ins=[0]*4
   for i in range(len(ev)):
    if i not in pi:ins[min(3,int(4*i/max(1,len(ev))))]+=1
   order.append(dict(family=family,id=rid,condition=c,block=j,cut=cut,audio=r.get('audio'),
    adapter=r.get('adapter'),scope=r.get('scope'),history=r.get('history'),
    bins=bins,insertions=ins,premature=bool(not r['generation']['eos'] or (g and (not ev or ev[-1][0]<g[-1][0]-.15)))))
 lines(D/'order_errors.jsonl',order)
 # Full path suffix results and paired effects.
 fp=D/'full_history_raw.jsonl'
 if fp.exists():
  raw=read(fp);base={r['id']:r for r in raw if r['condition']=='C0'};sc=[]
  for r in raw:
   rid=r['id'];cuts=(5,15,25) if r['condition']=='C0' else (r['cut'],)
   for cut in cuts:
    ev=[(t,k) for t,k in events(r,30) if t>=cut]
    g=[(t,k=='DB') for t,k in G[rid] if t>=cut]
    met=score(ev,g)
    sc.append(dict(id=rid,condition=r['condition'],cut=cut,metrics=met,mean_logp=avg(r.get('logp',[])),
      eos=r['generation']['eos'],changed=r.get('changed')))
  lines(D/'full_history_scored.jsonl',sc)
  groups=collections.defaultdict(dict)
  for r in sc:groups[r['cut'],r['condition']][r['id']]=r
  out={}
  for (cut,c),a in groups.items():
   z=dict(n=len(a),eos=avg([r['eos'] for r in a.values()]),
    f50={k:avg([r['metrics'][k]['f'] for r in a.values()]) for k in ('beat50','downbeat50')},
    mean_logp=avg([r['mean_logp'] for r in a.values()]))
   for ref in ('C0','C1','C2'):
    if ref==c or (cut,ref) not in groups:continue
    bb=groups[cut,ref];ids=sorted(set(a)&set(bb))
    z['minus_'+ref]={k:paired([a[i]['metrics'][k]['f']-bb[i]['metrics'][k]['f'] for i in ids]) for k in ('beat50','downbeat50')}
    if all(a[i]['mean_logp'] is not None and bb[i]['mean_logp'] is not None for i in ids):
     z['minus_'+ref]['logp']=paired([a[i]['mean_logp']-bb[i]['mean_logp'] for i in ids])
   out[f'{cut}|{c}']=z
  dump(D/'full_history_summary.json',out)
 # Factorial differences in differences, matched within recording.
 fac=[r for r in scores if r['family']=='factorial'];fi={(r['id'],r['adapter'],r['scope'],r['history']):r for r in fac}
 fids=sorted({r['id'] for r in fac})
 ints={}
 if fids:
  for metric in ('beat50','downbeat50','logp'):
   def val(i,a,s,h):
    r=fi[i,a,s,h]
    return r['token']['mean'] if metric=='logp' else r['metrics'][metric]['f']
   def interaction(i,h):
    return (val(i,'global','long',h)-val(i,'local','long',h))-(val(i,'global','short',h)-val(i,'local','short',h))
   for h in ('natural','correct'):ints[f'{metric}|adapter_x_scope|{h}']=paired([interaction(i,h) for i in fids])
   ints[f'{metric}|three_way']=paired([interaction(i,'correct')-interaction(i,'natural') for i in fids])
 dump(D/'factorial_interactions.json',ints)
if __name__=='__main__':main()
