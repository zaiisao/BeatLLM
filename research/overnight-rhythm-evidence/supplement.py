"""Pooled metrics, corpus strata and parser sensitivity from saved generations."""
from tracking import *
def main():
    man={r['id']:r for r in read(OLD/'manifest.jsonl')}
    gold={r['id']:r['events'] for r in read(OLD/'references.jsonl')}
    rows=read(OUT/'tracking_recordings.jsonl');groups=collections.defaultdict(list)
    for r in rows:groups[r['duration_s'],r['method']].append(r)
    idx={(r['id'],r['method']):r for r in rows};out={}
    for (d,m),rs in groups.items():
      z=dict(n=len(rs),pooled={},strata={})
      for k in rs[0]['continuous']:
        n=sum(r['continuous'][k]['matches'] for r in rs)
        ng=sum(sum(k.startswith('beat') or bool(db) for t,db in gold[r['id']]) for r in rs)
        npred=ng+sum(r['continuous'][k]['count_error'] for r in rs)
        a=rs[0]['continuous'][k]
        v=lambda field:sum((r['continuous'][k][field] or 0)*r['continuous'][k]['matches'] for r in rs)/n if n else None
        z['pooled'][k]=dict(matches=n,reference=ng,predicted=npred,
          f=2*n/(ng+npred) if ng+npred else 1.,precision=n/npred if npred else float(not ng),
          recall=n/ng if ng else float(not npred),bias_ms=v('bias_ms'),mae_ms=v('mae_ms'))
      base='fresh' if (d,'fresh') in groups else 'prior_fresh'
      for label,subset in [('ASAP',[r for r in rs if r['corpus'].lower()=='asap']),
                          ('non_ASAP',[r for r in rs if r['corpus'].lower()!='asap'])]:
        ps=[(r,idx[r['id'],base]) for r in subset if (r['id'],base) in idx]
        if ps:
          z['strata'][label]=dict(n=len(ps),**{k:dict(macro=statistics.mean(a['continuous'][k]['f'] for a,b in ps),
            difference=paired([a['continuous'][k]['f']-b['continuous'][k]['f'] for a,b in ps])) for k in ('beat20','downbeat20','beat50','downbeat50')})
      out[str(d)+'|'+m]=z
    dump(OUT/'pooled_and_strata.json',out)
    # Compare historical frame parser with unrounded typed extraction. Preserve validity separately.
    raw_full={r['id']:r for r in read(OUT/'context_baselines.jsonl')+read(OUT/'context_extra.jsonl')}
    paths={'B':gather(OUT/'windows_B.jsonl'),'C':gather(OUT/'windows_C_30_all.jsonl'),
      'A_local':gather(OUT/'local_fresh.jsonl')}
    for d in (10,20):paths['B'+str(d)]=gather(OUT/f'windows_B_{d}_all.jsonl')
    sens=[]
    for rid,p in raw_full.items():
      d=man[rid]['duration_s'];ev,v=parse(p['text'],d,'joint_list',p['eos'],permissive=True)
      sens.append(dict(id=rid,method='fresh',duration_s=d,valid=v,metrics=score(ev,gold[rid])))
    for name,group in paths.items():
      for rid,parts in group.items():
        d=man[rid]['duration_s']
        if len(parts)!=len(windows(d)):continue
        ev=[];valid=True
        for p in parts:
          v,ok=parse(p['text'],p['end']-p['start'],'joint_list',p['eos'],permissive=True)
          lo,hi=p['owned'];valid &= ok
          ev.extend((t+p['start'],k) for t,k in v if lo<=t+p['start']<hi)
        sens.append(dict(id=rid,method='B' if name.startswith('B') else name,duration_s=d,valid=valid,metrics=score(sorted(ev),gold[rid])))
    lines(OUT/'extraction_recordings.jsonl',sens)
    so={};gg=collections.defaultdict(list)
    for r in sens:gg[r['duration_s'],r['method']].append(r)
    for (d,m),rs in gg.items():
      so[str(d)+'|'+m]=dict(n=len(rs),valid=statistics.mean(r['valid'] for r in rs),
        macro={k:statistics.mean(r['metrics'][k]['f'] for r in rs) for k in rs[0]['metrics']})
    dump(OUT/'extraction_summary.json',so)
if __name__=='__main__':main()
