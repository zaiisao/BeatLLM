"""Compare independent generations and joint lists on matched recordings."""
from tracking import *
def main():
    man={r['id']:r for r in read(OLD/'manifest.jsonl') if r['duration_s']==30}
    gold={r['id']:r['events'] for r in read(OLD/'references.jsonl')}
    ctrl={r['id']:r for r in read(OUT/'context_baselines.jsonl')}
    windows_b=gather(OUT/'windows_B.jsonl')
    raw=[]
    for mode in ('full','B'):
      groups=collections.defaultdict(list)
      for r in read(OUT/f'standalone_{mode}.jsonl'):groups[r['id'],r['task']].append(r)
      for rid,m in man.items():
        assert rid in ctrl and rid in windows_b
        lists=[];valid=[]
        for task in ('beat_list','downbeat_list'):
          ps=groups[rid,task];assert len(ps)==(1 if mode=='full' else len(windows(30)))
          if mode=='full':
            p=ps[0];ev,v=parse(p['text'],30,task,p['eos']);ls=[t for t,k in ev];valid.append(v)
          else:
            ls=sorted(t for p in ps for t,k in p['events'])
            valid.append(all(parse(p['text'],p['end']-p['start'],task,p['eos'])[1] for p in ps))
          lists.append(ls)
        independent=combine(*lists)
        joint=(parse(ctrl[rid]['text'],30,'joint_list',ctrl[rid]['eos'])[0]
               if mode=='full' else window_events(windows_b[rid]))
        b,d=lists; jb=[t for t,k in joint];jd=[t for t,k in joint if k=='DB']
        agreement={}
        for kind,x,y in [('beat',b,jb),('downbeat',d,jd)]:
          agreement[kind]=dict(f50=f1(x,y,.05),count_difference=len(x)-len(y))
        agreement['standalone_downbeat_outside_beat']=len(d)-countmatch(b,d,.05)
        sb=score([(t,'B') for t in b],gold[rid]);sd=score([(t,'DB') for t in d],gold[rid])
        standalone={k:(sb[k] if k.startswith('beat') else sd[k]) for k in sb}
        raw.append(dict(id=rid,mode=mode,corpus=m['rows']['joint_list']['corpus'],
            standalone=standalone,combined=score(independent,gold[rid]),joint=score(joint,gold[rid]),
            agreement=agreement,valid=valid))
    lines(OUT/'standalone_scored.jsonl',raw);out={}
    for mode in ('full','B'):
      rs=[r for r in raw if r['mode']==mode]
      z=dict(n=len(rs),standalone={},combined={},joint={},paired_joint_minus_standalone={},agreement={})
      for k in rs[0]['standalone']:
        for method in ('standalone','combined','joint'):
          z[method][k]=statistics.mean(r[method][k]['f'] for r in rs)
        z['paired_joint_minus_standalone'][k]=paired([r['joint'][k]['f']-r['standalone'][k]['f'] for r in rs])
      for k in rs[0]['agreement']:
        v=rs[0]['agreement'][k]
        z['agreement'][k]=({m:statistics.mean(r['agreement'][k][m] for r in rs) for m in v}
                             if isinstance(v,dict) else sum(r['agreement'][k] for r in rs))
      z['standalone_valid']=[statistics.mean(r['valid'][j] for r in rs) for j in range(2)]
      out[mode]=z
    dump(OUT/'standalone_summary.json',out)
if __name__=='__main__':main()
