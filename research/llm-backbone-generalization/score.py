"""Score native generations against unquantized annotations; paired recording bootstrap."""
import argparse, collections, hashlib, json, math, re, statistics
from pathlib import Path
import numpy as np
from beatllm.evaluation.continuous import match_seconds
from beatllm.evaluation.parsing import parse_joint_events,parse_timestamp_list
from train import ROOT
D=Path('experiments/llm_backbone_generalization')
ANN=Path('/disk3/jaehoon/BeatLLM-migration/checkout/external/beat-this-annotations')
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def write(p,rs):
    with Path(p).open('w') as f:
        for r in rs:f.write(json.dumps(r,allow_nan=False)+'\n')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def truth(row,cache):
    rid=row['recording_id'];corpus,name=rid.split('/',1)
    assert corpus.lower()!='gtzan' and row['split']=='development'
    if rid not in cache:
        path=ANN/corpus/'annotations/beats'/(name+'.beats')
        assert digest(path)==row['target_annotation_sha256'],str(path)
        cache[rid]=[(float(z[0]),len(z)>1 and int(float(z[1]))==1)
                    for line in path.read_text().splitlines() if (z:=line.split())]
    start=float(row['start_frame'])/50;dur=float(row['duration_s'])
    return [(t-start,d) for t,d in cache[rid] if start<=t<start+dur]
def parsed(text,d,eos,task):
    if task=='joint_list':
        q=parse_joint_events(text,duration_s=d,eos=eos)
        # Match the historical recoverable parser, including '(DB)' and
        # space-separated event labels. Strict validity remains separate.
        lines=[v.strip() for v in text.splitlines() if v.strip()]
        pat=re.compile(r'^([-+]?\d+(?:\.\d{1,3})?)\s*(?:(?::|,)\s*|\s*)\(?\s*(DB|B)\s*\)?$',re.I)
        typed=[]
        for line in lines:
            m=pat.fullmatch(line)
            if not m:typed=[];break
            t=float(m[1])
            if 0<=t<d:typed.append((int(math.floor(t*50+.5))/50,m[2].upper()))
        if typed:return sorted(dict(typed).items()),q.strict_valid
        db=set(q.recoverable_downbeats)
        if q.recoverable_beats:return [(x/50,'DB' if x in db else 'B') for x in q.recoverable_beats],q.strict_valid
        nums=[float(x) for x in re.findall(r'(?<![A-Za-z])[-+]?(?:\d+(?:\.\d*)?|\.\d+)',text)]
        return [(v/50,'B') for v in sorted({int(math.floor(t*50+.5)) for t in nums if 0<=t<d})],q.strict_valid
    q=parse_timestamp_list(text,duration_s=d,eos=eos)
    return [(x/50,'DB' if task=='downbeat_list' else 'B') for x in q.recoverable_frames],q.strict_valid
def track(events,gold,task):
    out={}
    for kind in ('beat','downbeat'):
        if task=='beat_list' and kind=='downbeat' or task=='downbeat_list' and kind=='beat':continue
        p=[t for t,k in events if kind=='beat' or k=='DB']
        g=[t for t,k in gold if kind=='beat' or k]
        for ms in (20,50,70):
            z=match_seconds(g,p,ms/1000+1e-9)
            out[kind+str(ms)]=dict(f=z.f1,p=z.precision,r=z.recall,
                mae_ms=statistics.mean(z.errors_s)*1000 if z.errors_s else None,
                matches=z.matches,predicted=z.predicted,reference=z.reference,
                count_error=z.predicted-z.reference)
    return out
def qa(text,eos,row):
    p=text.strip();g=str(row['target_response']).strip();task=row['task']
    valid=bool(eos and re.fullmatch(r'(?:NONE|INSUFFICIENT|[+-]?\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)*)',p,re.I))
    exact=valid and p.upper()==g.upper()
    numeric=lambda s:bool(re.fullmatch(r'\d+(?:\.\d+)?',s))
    if valid and numeric(p) and numeric(g):
        exact=float(p)==float(g)
        within=abs(float(p)-float(g))<=(.51 if task=='overall_tempo' else .05+1e-9)
    else:
        if valid and task=='beats_per_complete_bar':
            norm=lambda v:tuple(x.strip() for x in v.upper().split(','))
            exact=norm(p)==norm(g)
        within=exact
    return dict(valid=valid,exact=bool(exact),within=bool(valid and within))
def evaluate(raw,manifest):
    out=[];cache={}
    for z in raw:
        row=manifest[z['index']]['row'];task=row['task'];d=float(row['duration_s'])
        if task.endswith('_list'):
            if 'windows' in z:
                ev=[];valid=True;eos=True
                for w in z['windows']:
                    v,ok=parsed(w['text'],w['end']-w['start'],w['eos'],task)
                    lo,hi=w['owned']
                    ev.extend((t+w['start'],k) for t,k in v if lo<=t+w['start']<hi)
                    valid &= ok;eos &= w['eos']
            else:
                ev,valid=parsed(z['text'],d,z['eos'],task);eos=z['eos']
            met=track(ev,truth(row,cache),task)
            out.append(dict(index=z['index'],panel=z['panel'],mode=z['mode'],task=task,
                recording_id=z['recording_id'],corpus=row['corpus'],valid=valid,eos=eos,
                metrics=met,events=ev))
        else:
            if 'windows' in z:
                parts=z['windows'];eos=all(w['eos'] for w in parts)
                texts=[w['text'].strip() for w in parts]
                if task=='overall_tempo':
                    nums=[float(t) for t in texts if re.fullmatch(r'\d+(?:\.\d+)?',t)]
                    text=str(statistics.median(nums)) if len(nums)==len(texts) else 'INVALID'
                elif task=='beats_per_complete_bar':
                    text=', '.join(t for t in texts if t.upper()!='NONE') or 'NONE'
                else:text='INVALID'
            else:
                text=z['text'];eos=z['eos']
                if 'local_offset_s' in z and task in ('first_after','last_before','next_downbeat',
                                                       'previous_downbeat','nearest_downbeat'):
                    answer=text.strip()
                    if re.fullmatch(r'\d+(?:\.\d+)?',answer):
                        value=float(answer)
                        text=f"{value+z['local_offset_s']:.2f}" if 0<=value<5 else 'INVALID'
            met=qa(text,eos,row)
            out.append(dict(index=z['index'],panel=z['panel'],mode=z['mode'],task=task,
                recording_id=z['recording_id'],corpus=row['corpus'],valid=met['valid'],
                eos=eos,qa=met))
    return out
def ci(vals):
    x=np.asarray(vals,float);rng=np.random.default_rng(20261223)
    if not len(x):return None
    means=np.concatenate([x[rng.integers(len(x),size=(min(500,20000-i),len(x)))].mean(1)
                          for i in range(0,20000,500)])
    return [float(v) for v in np.quantile(means,[.025,.975])]
def recording_mean(rows, getter):
    groups=collections.defaultdict(list)
    for r in rows:
        value=getter(r)
        if value is not None:groups[r['recording_id']].append(value)
    return statistics.mean(statistics.mean(v) for v in groups.values()) if groups else None
def summarize(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[r['panel'],r['mode'],r['task']].append(r)
    summary={}
    for key,rs in sorted(groups.items()):
        z=dict(n=len(rs),recordings=len({r['recording_id'] for r in rs}),
            validity=recording_mean(rs,lambda r:r['valid']),eos=recording_mean(rs,lambda r:r['eos']))
        if 'qa' in rs[0]:
            z['qa']={k:recording_mean(rs,lambda r:r['qa'][k]) for k in rs[0]['qa']}
        else:
            z['metrics']={}
            for k in rs[0]['metrics']:
                z['metrics'][k]={}
                for field in rs[0]['metrics'][k]:
                    vs=[r['metrics'][k][field] for r in rs if r['metrics'][k][field] is not None]
                    if vs:
                        z['metrics'][k][field]=recording_mean(rs,lambda r:r['metrics'][k][field])
                z['metrics'][k]['question_macro_f']=statistics.mean(r['metrics'][k]['f'] for r in rs)
                ns=sum(r['metrics'][k]['matches'] for r in rs)
                npred=sum(r['metrics'][k]['predicted'] for r in rs)
                nref=sum(r['metrics'][k]['reference'] for r in rs)
                z['metrics'][k]['pooled_f']=2*ns/(npred+nref) if npred+nref else 1.
                z['metrics'][k]['pooled_precision']=ns/npred if npred else float(not nref)
                z['metrics'][k]['pooled_recall']=ns/nref if nref else float(not npred)
                z['metrics'][k]['pooled_mae_ms']=(sum((r['metrics'][k]['mae_ms'] or 0)*r['metrics'][k]['matches'] for r in rs)/ns if ns else None)
                valid=[r['metrics'][k]['f'] for r in rs if r['valid']]
                z['metrics'][k]['strict_valid_f']=recording_mean([r for r in rs if r['valid']],lambda r:r['metrics'][k]['f'])
                z['metrics'][k]['strict_zero_invalid_f']=recording_mean(rs,lambda r:r['metrics'][k]['f'] if r['valid'] else 0)
        summary['|'.join(key)]=z
    return summary
def paired(a,b):
    # Average within recording before bootstrap; never treat questions as independent.
    groups=collections.defaultdict(list)
    for x in a:
        y=b.get((x['index'],x['mode']))
        if not y:continue
        if 'qa' in x:diff={'within':float(x['qa']['within'])-float(y['qa']['within'])}
        else:diff={k:x['metrics'][k]['f']-y['metrics'][k]['f'] for k in x['metrics']}
        for k,v in diff.items():groups[x['panel'],x['mode'],x['task'],k,x['recording_id']].append(v)
    vals=collections.defaultdict(list)
    for (*key,rid),vs in groups.items():vals[tuple(key)].append(statistics.mean(vs))
    return {'|'.join(k):dict(n_recordings=len(v),difference=statistics.mean(v),ci95=ci(v)) for k,v in vals.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--name',required=True)
    a=p.parse_args();manifest=read(D/'dev.jsonl');rows=evaluate(read(a.raw),manifest)
    write(D/(a.name+'_recordings.jsonl'),rows)
    (D/(a.name+'_summary.json')).write_text(json.dumps(summarize(rows),indent=2)+'\n')
    corp={c:summarize([r for r in rows if r['corpus']==c]) for c in sorted({r['corpus'] for r in rows})}
    (D/(a.name+'_corpora.json')).write_text(json.dumps(corp,indent=2)+'\n')
if __name__=='__main__':main()
