"""Descriptive sequence error profiles. Errors after the first are not causal proof."""
from tracking import *
def detail(ev,g,d,seams):
    gold=[t for t,k in g];pred=[t for t,k in ev]
    ps=match(gold,pred,.05);gi={i for i,j in ps};pj={j for i,j in ps}
    missing=[i for i in range(len(gold)) if i not in gi];extra=[j for j in range(len(pred)) if j not in pj]
    wrong=[(i,j) for i,j in ps if bool(g[i][1])!=(ev[j][1]=='DB')]
    errs=[gold[i] for i in missing]+[pred[j] for j in extra]+[gold[i] for i,j in wrong]
    first=min(errs) if errs else d
    bins=[]
    for q in range(4):
      lo=d*q/4;hi=d*(q+1)/4
      e=[abs(pred[j]-gold[i])*1000 for i,j in ps if lo<=gold[i]<hi]
      bins.append(dict(reference=sum(lo<=t<hi for t in gold),missing=sum(lo<=gold[i]<hi for i in missing),
        inserted=sum(lo<=pred[j]<hi for j in extra),wrong_type=sum(lo<=gold[i]<hi for i,j in wrong),
        matched=len(e),mae_ms=statistics.mean(e) if e else None))
    ratio=None
    if len(gold)>2 and len(pred)>2:
        ratio=statistics.median(b-a for a,b in zip(pred,pred[1:]))/statistics.median(b-a for a,b in zip(gold,gold[1:]))
    level='unknown' if ratio is None else next((str(v) for v in (.5,2,3,1/3) if abs(ratio-v)<.12*v),'same_or_other')
    near=lambda t:any(abs(t-s)<.100000001 for s in seams)
    db=[t for t,k in g if k]
    partial=sum(t<db[0] or t>=db[-1] for t in gold) if len(db)>=2 else len(gold)
    return dict(first_error_s=first if first<d else None,quartiles=bins,metrical_ratio=ratio,metrical_level=level,
      seam_reference=sum(near(t) for t in gold),seam_missing=sum(near(gold[i]) for i in missing),
      interior_reference=sum(not near(t) for t in gold),interior_missing=sum(not near(gold[i]) for i in missing),
      partial_bar_reference=partial,partial_bar_missing=sum((gold[i]<db[0] or gold[i]>=db[-1]) for i in missing) if len(db)>=2 else len(missing),
      post_first_reference=sum(t>first+EPS for t in gold),post_first_missing=sum(gold[i]>first+EPS for i in missing))
def main():
    man={r['id']:r for r in read(OLD/'manifest.jsonl')};gold={r['id']:r['events'] for r in read(OLD/'references.jsonl')}
    full={r['id']:r for r in read(OUT/'context_baselines.jsonl')+read(OUT/'context_extra.jsonl')}
    groups={'B':gather(OUT/'windows_B.jsonl'),'C':gather(OUT/'windows_C_30_all.jsonl'),'A':gather(OUT/'local_fresh.jsonl')}
    for d in (10,20):
      for rid,ps in gather(OUT/f'windows_B_{d}_all.jsonl').items():groups['B'][rid]=ps
    out=[]
    for rid,p in full.items():
      d=man[rid]['duration_s']
      if d==5:continue
      ev=parse(p['text'],d,'joint_list',p['eos'])[0]
      out.append(dict(id=rid,duration_s=d,method='D',**detail(ev,gold[rid],d,[])))
      for name,group in groups.items():
        if rid not in group:continue
        ps=group[rid];ev=window_events(ps);seams=[z['owned'][0] for z in ps if z['owned'][0]>0]
        out.append(dict(id=rid,duration_s=d,method=name,**detail(ev,gold[rid],d,seams)))
    lines(OUT/'error_profiles.jsonl',out);z={};by=collections.defaultdict(list)
    for r in out:by[r['duration_s'],r['method']].append(r)
    for (d,m),rs in by.items():
      v=dict(n=len(rs),metrical_level=dict(collections.Counter(r['metrical_level'] for r in rs)))
      for k in ('seam_reference','seam_missing','interior_reference','interior_missing','partial_bar_reference',
                'partial_bar_missing','post_first_reference','post_first_missing'):v[k]=sum(r[k] for r in rs)
      v['quartiles']=[{k:sum(r['quartiles'][q][k] for r in rs) for k in
                       ('reference','missing','inserted','wrong_type','matched')} for q in range(4)]
      z[str(d)+'|'+m]=v
    dump(OUT/'error_profiles_summary.json',z)
if __name__=='__main__':main()
