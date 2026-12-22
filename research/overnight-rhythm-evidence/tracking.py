"""Rescore persisted generation, including opening-context and seam diagnostics."""
from timing import *
def parsed(p,d):
    return parse(p['text'],d,'joint_list',p['eos'])
def gather(path):
    if not path.exists():return {}
    groups=collections.defaultdict(list)
    for r in read(path):groups[r['id']].append(r)
    return groups
def window_events(parts):
    return sorted((t,k) for p in parts for t,k in p['events'])
def win_valid(parts):
    return all(parse(p['text'],p['end']-p['start'],'joint_list',p['eos'])[1] for p in parts)
def error_detail(ev,g,d,seams):
    p=[t for t,k in ev];gold=[t for t,k in g]
    ps=match(gold,p,.05);gi={i for i,j in ps};pj={j for i,j in ps}
    types=sum((ev[j][1]=='DB')!=bool(g[i][1]) for i,j in ps)
    bad=[gold[i] for i in range(len(g)) if i not in gi]
    false=[p[j] for j in range(len(p)) if j not in pj]
    first=min(bad+false) if bad or false else None
    near=lambda t:any(abs(t-s)<=.10+EPS for s in seams)
    bins=[0,0,0,0]
    for t in bad:bins[min(3,int(4*t/d))]+=1
    return dict(missing=len(bad),inserted=len(false),wrong_type=types,duplicates=len(p)-len(set(p)),
        first_error_s=first,missing_by_quartile=bins,seam_missing=sum(near(t) for t in bad),
        seam_inserted=sum(near(t) for t in false),seam_gold=sum(near(t) for t in gold),
        after_first_error_missing=sum(t>first+EPS for t in bad) if first is not None else 0)
def main():
    man=read(OLD/'manifest.jsonl');gold={r['id']:r['events'] for r in read(OLD/'references.jsonl')}
    by={(r['duration_s'],r['recording_id']):r for r in man}
    fresh={r['id']:r for r in read(OLD/'original_0.jsonl')}
    ctrl={r['id']:r for r in read(OUT/'context_baselines.jsonl')} if (OUT/'context_baselines.jsonl').exists() else {}
    if (OUT/'context_extra.jsonl').exists():
        ctrl.update({r['id']:r for r in read(OUT/'context_extra.jsonl')})
    b=gather(OUT/'windows_B.jsonl');c=gather(OUT/'windows_C_30_all.jsonl')
    extra={d:gather(OUT/f'windows_B_{d}_all.jsonl') for d in (10,20)}
    historical_local=gather(OLD/'segments_local.jsonl')
    local=gather(OUT/'local_fresh.jsonl')
    out=[];opening=[];excluded=[]
    def add(r,method,ev,valid,eos,cost,seams=[]):
        d=r['duration_s'];g=gold[r['id']]
        sc=score(ev,g);fr=score(ev,g,frame=True)
        out.append(dict(id=r['id'],corpus=r['rows']['joint_list']['corpus'],duration_s=d,
          method=method,valid=valid,eos=eos,continuous=sc,frame=fr,
          strict_f50={k:sc[k]['f'] if valid else 0 for k in ('beat50','downbeat50')},
          errors=error_detail(ev,g,d,seams),cost=cost))
    for r in man:
        ident=r['id'];d=r['duration_s']
        p=ctrl.get(ident,fresh[ident]);ev,v=parsed(p,d)
        add(r,'fresh' if ident in ctrl else 'prior_fresh',ev,v,p['eos'],
            dict(input=p.get('input_tokens'),output=p.get('generated_tokens'),generation_s=p.get('amortized_latency_s')))
        add(r,'native_viterbi',native_events(r['native']),True,True,dict(input=0,output=0))
        if d==5:continue
        groups=[('B',b),('C',c),('A_local',local),('A_historical',historical_local)] if d==30 else [('B',extra[d]),('A_local',local),('A_historical',historical_local)]
        for name,group in groups:
            parts=group.get(ident,[])
            if len(parts)!=len(windows(d)):continue
            assert len({p['window'] for p in parts})==len(parts)
            assert all(all(p['owned'][0]<=t<p['owned'][1] for t,k in p['events']) for p in parts)
            ev=window_events(parts);seams=[p['owned'][0] for p in parts if p['owned'][0]>0]
            costs=dict(input=sum(p['input_tokens'] for p in parts),output=sum(p['generated_tokens'] for p in parts),
                generation_s=sum(p['amortized_latency_s'] for p in parts),
                prep_shared_s=max(p.get('preparation_s_shared',0) for p in parts))
            add(r,name,ev,win_valid(parts),all(p['eos'] for p in parts),costs,seams)
        if d!=30:continue
        short=by.get((5,r['recording_id']))
        if not short or short['rows']['joint_list']['start_frame']!=r['rows']['joint_list']['start_frame']:
            excluded.append(dict(id=ident,reason='different_start'));continue
        gs=gold[short['id']];gl=[x for x in gold[ident] if x[0]<5]
        common=[x for x in gl if any(abs(x[0]-y[0])<1e-6 and x[1]==y[1] for y in gs)]
        mismatch=len(common)!=len(gs) or len(common)!=len(gl)
        if mismatch:excluded.append(dict(id=ident,reason='reference_boundary',short=len(gs),long=len(gl),common=len(common)))
        if not parts or not b.get(ident) or not c.get(ident) or short['id'] not in ctrl:continue
        paths={'A':parsed(ctrl[short['id']],5),
               'B':parsed(b[ident][0],5),'C':parsed(c[ident][0],5),'D':([(t,k) for t,k in parsed(p,30)[0] if t<5],parsed(p,30)[1]),
               'NA':(native_events(short['native']),True),
               'ND':([(t,k) for t,k in native_events(r['native']) if t<5],True)}
        for name,(ev,valid) in paths.items():
            for refname,g in [('common',common),('long_reference',gl),('short_reference',gs)]:
                opening.append(dict(id=ident,path=name,reference=refname,valid=valid,
                    metrics=score([(t,k) for t,k in ev if 0<=t<5],g)))
    lines(OUT/'tracking_recordings.jsonl',out);lines(OUT/'opening_recordings.jsonl',opening)
    dump(OUT/'opening_exclusions.json',excluded)
    summarize(out,opening)
def summarize(out,opening):
    idx={(r['id'],r['method']):r for r in out}
    groups=collections.defaultdict(list)
    for r in out:groups[r['duration_s'],r['method']].append(r)
    summary={};contrasts={}
    def ag(rs):
        z={}
        for k in rs[0]['continuous']:
            vals=[r['continuous'][k] for r in rs]
            v={}
            for m in vals[0]:
                a=[x[m] for x in vals if x[m] is not None]
                if a:v[m]=statistics.mean(a)
            z[k]=v
        return z
    for (d,m),rs in sorted(groups.items()):
        summary[f'{d}|{m}']=dict(n=len(rs),metrics=ag(rs),valid=statistics.mean(r['valid'] for r in rs),
            eos=statistics.mean(r['eos'] for r in rs),strict_f50={k:statistics.mean(r['strict_f50'][k] for r in rs) for k in ('beat50','downbeat50')},
            frame_f50={k:statistics.mean(r['frame'][k]['f'] for r in rs) for k in ('beat50','downbeat50')},
            errors={k:sum(r['errors'][k] for r in rs) for k in ('missing','inserted','wrong_type','duplicates','seam_missing','seam_inserted','seam_gold')},
            cost={k:statistics.mean(v) for k in rs[0]['cost'] if (v:=[r['cost'][k] for r in rs if isinstance(r['cost'].get(k),(int,float))])})
        base='fresh' if (d,'fresh') in groups else 'prior_fresh'
        pairs=[(r,idx[r['id'],base]) for r in rs if (r['id'],base) in idx]
        if m!=base and pairs:
            cc={}
            for k in rs[0]['continuous']:
                cc[k]=paired([a['continuous'][k]['f']-b['continuous'][k]['f'] for a,b in pairs])
            cc['corpus']={}
            for corp in sorted({a['corpus'] for a,b in pairs}):
                cp=[(a,b) for a,b in pairs if a['corpus']==corp]
                cc['corpus'][corp]=dict(n=len(cp),**{k:paired([a['continuous'][k]['f']-b['continuous'][k]['f'] for a,b in cp]) for k in ('beat50','downbeat50')})
            cc['leave_one_corpus_out']={}
            for corp in cc['corpus']:
                cp=[(a,b) for a,b in pairs if a['corpus']!=corp]
                if cp:cc['leave_one_corpus_out'][corp]={k:paired([a['continuous'][k]['f']-b['continuous'][k]['f'] for a,b in cp]) for k in ('beat50','downbeat50')}
            contrasts[f'{d}|{m}_minus_{base}']=cc
    for d in (10,20,30):
      for a,b in [('B','A_local'),('C','B'),('C','A_local'),('A_local','A_historical'),('B','native_viterbi'),('A_local','native_viterbi')]:
        ps=[(r,idx[r['id'],b]) for r in groups.get((d,a),[]) if (r['id'],b) in idx]
        if ps:
          contrasts[f'{d}|{a}_minus_{b}']={k:paired([x['continuous'][k]['f']-y['continuous'][k]['f'] for x,y in ps])
             for k in ps[0][0]['continuous']}
    oi={(r['id'],r['path'],r['reference']):r for r in opening}
    og=collections.defaultdict(list)
    for r in opening:og[r['path'],r['reference']].append(r)
    os={};oc={}
    for (path,ref),rs in sorted(og.items()):
        os[path+'|'+ref]=dict(n=len(rs),metrics=ag([dict(continuous=r['metrics']) for r in rs]))
        for base in ('A','B','C','D'):
            if path==base:continue
            ps=[(r,oi[r['id'],base,ref]) for r in rs if (r['id'],base,ref) in oi]
            if ps:oc[f'{path}_minus_{base}|{ref}']={k:paired([a['metrics'][k]['f']-b['metrics'][k]['f'] for a,b in ps]) for k in rs[0]['metrics']}
    # Difference of opening context gains, paired by recording.
    ps=[r for r in opening if r['path']=='A' and r['reference']=='common' and all((r['id'],p,'common') in oi for p in 'BCD')]
    if ps:
        oc['context_gain_difference']={k:paired([(oi[r['id'],'D','common']['metrics'][k]['f']-r['metrics'][k]['f'])-
          (oi[r['id'],'B','common']['metrics'][k]['f']-r['metrics'][k]['f']) for r in ps]) for k in ps[0]['metrics']}
    ps=[r for r in opening if r['path']=='A' and r['reference']=='common' and
          all((r['id'],p,'common') in oi for p in ('D','NA','ND'))]
    if ps:
        oc['o2_minus_native_context_gain']={k:paired([
          (oi[r['id'],'D','common']['metrics'][k]['f']-r['metrics'][k]['f'])-
          (oi[r['id'],'ND','common']['metrics'][k]['f']-oi[r['id'],'NA','common']['metrics'][k]['f'])
          for r in ps]) for k in ps[0]['metrics']}
    dump(OUT/'tracking_summary.json',summary);dump(OUT/'tracking_contrasts.json',contrasts)
    dump(OUT/'opening_summary.json',os);dump(OUT/'opening_contrasts.json',oc)
if __name__=='__main__':main()
