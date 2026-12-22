"""Score persisted free QA separately from deterministic event calculations."""
import sys,json,re,statistics,collections
from pathlib import Path
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from probes import freeze,labels,sha,np
from timing import *
def parse_answer(s,task,eos):
    s=s.strip()
    if not eos:return None
    if task=='tempo':
        if s=='INSUFFICIENT':return 'INSUFFICIENT'
        return float(s) if re.fullmatch(r'\d+(?:\.\d+)?',s) else None
    if s=='NONE':return []
    return [int(x.strip()) for x in s.split(',')] if re.fullmatch(r'[1-9]\d*(?:\s*,\s*[1-9]\d*)*',s) else None
def event_answer(ev):
    beats=sorted(t for t,k in ev);downs=sorted(t for t,k in ev if k=='DB')
    tempo=60/statistics.median([b-a for a,b in zip(beats,beats[1:])]) if len(beats)>=2 else 'INSUFFICIENT'
    bars=[sum(a<=t<b for t in beats) for a,b in zip(downs,downs[1:])]
    return dict(tempo=tempo,bars=bars)
def truth(r):
    bs=[]
    for l in Path(r['annotation']).read_text().splitlines():
        z=l.split()
        if len(z)>=2:
            t=float(z[0])-r['start_frame']/50
            if 0<=t<10:bs.append((t,'DB' if int(float(z[1]))==1 else 'B'))
    assert sha(r['annotation'])==r['annotation_sha256']
    return event_answer(bs)
def evalone(pred,g,task):
    valid=pred is not None
    if task=='tempo':
        num=isinstance(pred,(int,float)) and isinstance(g,(int,float))
        return dict(valid=valid,exact=valid and (round(pred,1)==round(g,1) if num else pred==g),
                    within=valid and (abs(pred-g)<=.51 if num else pred==g),mae=abs(pred-g) if num else None)
    def mode(v):return collections.Counter(v).most_common(1)[0][0] if v else None
    return dict(valid=valid,exact=valid and pred==g,first=valid and (pred[:1]==g[:1]),
       modal=valid and mode(pred)==mode(g),length=valid and len(pred)==len(g),
       ordered_fraction=sum(a==b for a,b in zip(pred,g))/max(len(pred),len(g),1) if valid else 0.)
def main():
    man=freeze()['dev'];by={r['id']:r for r in man};gold={k:truth(r) for k,r in by.items()}
    raw=read(OUT/'qa_raw.jsonl');idx={(r['id'],r['condition'],r['task']):r for r in raw}
    assert len(idx)==len(raw)
    rows=[]
    for r in raw:
        ident,cond,task=r['id'],r['condition'],r['task']
        p=parse_answer(r['text'],task,r['eos']);g=gold[ident][task]
        z=dict(id=ident,condition=cond,task=task,prediction=p,gold=g,metrics=evalone(p,g,task))
        did=r['donor_id']
        if did:
            dg=gold[did][task];base=idx.get((ident,'actual',task))
            bp=parse_answer(base['text'],task,base['eos']) if base else None
            z.update(donor_id=did,donor_gold=dg,donor_target_differs=dg!=g,
                follows_donor=bool(p is not None and p==dg))
            if task=='tempo' and all(isinstance(x,(int,float)) for x in (p,bp,dg)):
                z['toward_donor']=abs(bp-dg)-abs(p-dg)
        rows.append(z)
    # Deterministic event calculations use identical 10s crops.
    old={(r['recording_id'],r['duration_s']):r for r in read(OLD/'manifest.jsonl')}
    pred={(r['id'],r['task']):r for r in read(OLD/'original_0.jsonl')}
    for ident,r in by.items():
        e=old[ident,10];assert e['rows']['joint_list']['start_frame']==r['start_frame']
        p=pred[e['id'],'joint_list']
        ev=parse(p['text'],10,'joint_list',p['eos'])[0]
        for name,events in [('native_deterministic',native_events(e['native'])),('o2_joint_deterministic',ev)]:
            a=event_answer(events)
            for task in ('tempo','bars'):
                rows.append(dict(id=ident,condition=name,task=task,prediction=a[task],gold=gold[ident][task],
                                 metrics=evalone(a[task],gold[ident][task],task)))
    lines(OUT/'qa_scored.jsonl',rows)
    groups=collections.defaultdict(list)
    for r in rows:groups[r['condition'],r['task']].append(r)
    lookup={(r['id'],r['condition'],r['task']):r for r in rows}
    out={}
    for (c,t),rs in groups.items():
        z=dict(n=len(rs))
        for k in rs[0]['metrics']:
            v=[r['metrics'][k] for r in rs if r['metrics'][k] is not None]
            z[k]=statistics.mean(v) if v else None
        if c!='actual':
            ps=[(r,lookup[r['id'],'actual',t]) for r in rs if (r['id'],'actual',t) in lookup]
            z['vs_actual']={k:paired([float(a['metrics'][k])-float(b['metrics'][k]) for a,b in ps])
              for k in ('exact','within','valid','first','modal','ordered_fraction')
              if ps and k in ps[0][0]['metrics'] and ps[0][0]['metrics'][k] is not None and ps[0][1]['metrics'][k] is not None}
            if t=='tempo':
                errs=[a['metrics']['mae']-b['metrics']['mae'] for a,b in ps
                      if a['metrics']['mae'] is not None and b['metrics']['mae'] is not None]
                if errs:z['mae_minus_actual']=paired(errs)
        ds=[r for r in rs if r.get('donor_target_differs')]
        if ds:
            z['different_target_n']=len(ds);z['follows_donor']=statistics.mean(r['follows_donor'] for r in ds)
            movement=[r['toward_donor'] for r in ds if 'toward_donor' in r]
            if movement:z['toward_donor_bpm']=dict(n=len(movement),mean=statistics.mean(movement),paired=paired(movement))
            if t=='bars':
                modal=lambda x:collections.Counter(x).most_common(1)[0][0] if isinstance(x,list) and x else None
                ps=[(r,lookup.get((r['id'],'actual',t))) for r in ds]
                z['donor_modal_movement']=paired([int(modal(r['prediction'])==modal(r['donor_gold']))-
                  int(modal(b['prediction'])==modal(r['donor_gold'])) for r,b in ps if b]) if any(b for r,b in ps) else None
        out[c+'|'+t]=z
    dump(OUT/'qa_summary.json',out)
if __name__=='__main__':main()
