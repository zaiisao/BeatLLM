"""Continuous and quantized scoring, error modes, and paired recording bootstrap."""
import collections,math,re,statistics,json
from data import *
from beatllm.evaluation.parsing import parse_joint_events,parse_timestamp_list
from beatllm.evaluation.continuous import match_seconds
from beatllm.evaluation.metrics import match_events_frames
ANN=Path('/disk3/jaehoon/BeatLLM-migration/checkout/external/beat-this-annotations')
def references(rows):
    cache={};out={}
    for e in rows:
        r=e['rows']['joint_list'];rid=e['recording_id'];start=int(r['start_frame']);dur=e['duration_s']
        corpus,name=rid.split('/',1);p=ANN/corpus/'annotations/beats'/(name+'.beats')
        if p not in cache:
            assert sha(p)==r['target_annotation_sha256']
            cache[p]=[(float(v[0]),len(v)>1 and int(float(v[1]))==1) for l in p.read_text().splitlines() if (v:=l.split())]
        out[e['id']]=[(t-start/50,db) for t,db in cache[p] if start/50<=t<(start/50+dur) and 0<=round((t-start/50)*50)<dur*50]
    return out
def combine(beats,downs):
    # Globally nearest eligible pair, stable ties. Each event is used at most once.
    pairs=sorted((abs(b-d),i,j) for i,b in enumerate(beats) for j,d in enumerate(downs) if abs(b-d)<=.04000001)
    usedb=set();usedd=set()
    for _,i,j in pairs:
        if i not in usedb and j not in usedd:usedb.add(i);usedd.add(j)
    return sorted([(b,'B') for i,b in enumerate(beats) if i not in usedb]+[(d,'DB') for d in downs])
def parse(text,dur,task,eos=True,permissive=False):
    if task=='joint_list':
        if not permissive:
            q=parse_joint_events(text,duration_s=dur,eos=eos)
            # Reproduce the historical recover_joint parser used by score_joint_panel.
            lines=[x.strip() for x in text.splitlines() if x.strip()]
            pat=re.compile(r'^([-+]?\d+(?:\.\d{1,3})?)\s*(?:(?::|,)\s*|\s*)\(?\s*(DB|B)\s*\)?$',re.I)
            typed=[]
            for line in lines:
                m=pat.fullmatch(line)
                if not m:typed=[];break
                t=float(m[1])
                if 0<=t<dur:typed.append((math.floor(t*50+.5)/50,m[2].upper()))
            if typed:return sorted(dict(typed).items()),q.strict_valid
            if q.recoverable_beats:
                db=set(q.recoverable_downbeats)
                return [(v/50,'DB' if v in db else 'B') for v in q.recoverable_beats],q.strict_valid
            nums=[float(x) for x in re.findall(r'(?<![A-Za-z])[-+]?(?:\d+(?:\.\d*)?|\.\d+)',text)]
            return [(v/50,'B') for v in sorted({int(math.floor(t*50+.5)) for t in nums if 0<=t<dur})],q.strict_valid
        found={}
        for m in re.finditer(r'(?<![\w.])(\d+(?:\.\d+)?)\s*[:|,-]?\s*(DB|B)\b',text,re.I):
            t=float(m[1]);k=m[2].upper()
            if 0<=t<dur:found[t]=k
        return sorted(found.items()),parse_joint_events(text,duration_s=dur,eos=eos).strict_valid
    q=parse_timestamp_list(text,duration_s=dur,eos=eos)
    if permissive:
        ts=[float(m[0]) for m in re.finditer(r'(?<![\w.])\d+(?:\.\d+)?(?![\w.])',text)]
        return [(t,'DB' if task=='downbeat_list' else 'B') for t in sorted(set(ts)) if t<dur],q.strict_valid
    return [(v/50,'DB' if task=='downbeat_list' else 'B') for v in q.recoverable_frames],q.strict_valid
def metric(events,gold,task,dur):
    result={}
    for kind in ('beat','downbeat'):
        if task=='beat_list' and kind=='downbeat' or task=='downbeat_list' and kind=='beat':continue
        p=[t for t,k in events if kind=='beat' or k=='DB'];g=[t for t,db in gold if kind=='beat' or db]
        for ms in (20,50,70):
            z=match_seconds(g,p,ms/1000+1e-9)
            result[f'{kind}_f{ms}']=z.f1;result[f'{kind}_p{ms}']=z.precision;result[f'{kind}_r{ms}']=z.recall
            result[f'{kind}_mae{ms}_ms']=statistics.mean(z.errors_s)*1000 if z.errors_s else None
            result[f'{kind}_counts{ms}']=[z.matches,z.predicted,z.reference,sum(z.errors_s)*1000]
            f=match_events_frames([round(t*50) for t in g],[round(t*50) for t in p],int(ms/20))
            result[f'{kind}_frame_f{ms}']=f.f1
    return result
def classify(ev,gold,valid,eos):
    b=[t for t,k in ev];db=[t for t,k in ev if k=='DB'];g=[t for t,k in gold]
    out={'downbeat_only':bool(ev and all(k=='DB' for t,k in ev)),
         'ordinary_only':bool(ev and not db),'premature':bool(not eos or (g and (not b or max(b)<max(g)-.15))),
         'format_error':not valid}
    if len(b)>=3 and len(g)>=3:
        bp=statistics.median(y-x for x,y in zip(b,b[1:]) if y>x);gp=statistics.median(y-x for x,y in zip(g,g[1:]) if y>x)
        ratio=bp/gp
        out['metrical_level']=any(abs(ratio-v)<.12*v for v in (.5,2,3,1/3))
        f=match_seconds(g,b,.05).f1;loose=match_seconds(g,b,.15).f1
        out['phase_error']=bool(not out['metrical_level'] and f<.5 and loose<.7 and abs(ratio-1)<.15)
    else:out.update(metrical_level=False,phase_error=False)
    out['count_error']=abs(len(b)-len(g))>max(1,.1*len(g))
    out['local_timing_error']=bool(b and g and match_seconds(g,b,.07).f1>match_seconds(g,b,.02).f1+.1)
    return out
def bootstrap(v,seed=20261220):
    import numpy as np
    x=np.asarray(v,float)
    if not len(x):return None
    rng=np.random.default_rng(seed);a=x[rng.integers(0,len(x),(20000,len(x)))].mean(1)
    return [float(np.quantile(a,.025)),float(np.quantile(a,.975))]
