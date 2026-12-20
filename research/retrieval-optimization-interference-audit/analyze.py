"""Analyze historical structured outputs and frozen-panel generations without model access."""
import json, re, math, collections, statistics, random
from pathlib import Path
from common import ROOT, OUT, EXPECTED, O2, RUNS, checkpoint, sha
SIS=ROOT/'experiments/structured_intermediate_supervision'
REL=ROOT/'experiments/qc_retrieval/manifests/eval_relational.jsonl'
def read(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def number(x):
    x=str(x).strip()
    if x.upper()=='NONE': return None
    if re.fullmatch(r'\d+(?:\.\d+)?',x): return float(x)
    raise ValueError(x)
def field(text,key):
    m=re.search(r'(?m)^'+key+r':\s*(NONE|\d+(?:\.\d+)?)\s*$',text)
    if not m: raise ValueError(key)
    return number(m[1])
def equal(a,b,tol=.05): return a is None and b is None or a is not None and b is not None and abs(a-b)<=tol+1e-8
def fmt(f): return None if f is None else f/50
def summarize_history():
    rows=read(REL); preds=read(SIS/'eval/arm_C_relational_struct.jsonl')
    assert len(rows)==len(preds)==600
    flags=[]
    for r,p in zip(rows,preds):
        assert r['recording_id']==p['recording_id'] and r['task']==p['task'] and float(r['duration_s'])==float(p['duration_s'])
        assert r['target_response']==p['expected_answer'] and float(r['reference_time_s'])==float(p['reference_time_s'])
        task=r['task']; beat=task in ('first_after','last_before')
        frames=r['target_frames'] if beat else r['target_downbeat_frames']; ref=float(r['reference_time_s'])
        prev=max((f for f in frames if f/50<ref-1e-6),default=None)
        nxt=min((f for f in frames if f/50>ref+1e-6),default=None)
        gold=number(r['target_response'])
        exact_event=next((f for f in frames if abs(f/50-ref)<1e-6),None)
        def derive(a,b):
            if task in ('first_after','next_downbeat'): return b
            if task in ('last_before','previous_downbeat'): return a
            return min((v for v in (a,b) if v is not None),key=lambda v:(abs(v-ref),v),default=None)
        raw=p['raw_response']; kind='BEAT' if beat else 'DOWNBEAT'
        try: a=field(raw,'PREVIOUS_'+kind); b=field(raw,'NEXT_'+kind); ans=field(raw,'ANSWER'); valid=True
        except ValueError: a=b=ans=None; valid=False
        derived=derive(a,b) if valid else None
        flags.append({'example_id':r['example_id'],'recording_id':r['recording_id'],'task':task,
            'previous_correct':valid and equal(a,fmt(prev)), 'next_correct':valid and equal(b,fmt(nxt)),
            'both_correct':valid and equal(a,fmt(prev)) and equal(b,fmt(nxt)),
            'answer_correct':valid and equal(ans,gold), 'consistent':valid and equal(ans,derived,1e-8),
            'target_derivable_from_strict_neighbors':equal(derive(fmt(prev),fmt(nxt)),gold,1e-8),
            'reference_equals_event':exact_event is not None,
            'gold_matches_annotation_operation':equal(derive(fmt(prev),fmt(nxt)) if task!='nearest_downbeat' else
              min((f/50 for f in frames),key=lambda v:(abs(v-ref),v),default=None),gold,1e-8),
            'valid':valid})
    (OUT/'historical_structured_audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in flags))
    n=len(flags); both=[r for r in flags if r['both_correct']]
    result={'n':n,'previous_accuracy':sum(r['previous_correct'] for r in flags)/n,
      'next_accuracy':sum(r['next_correct'] for r in flags)/n,'both_accuracy':len(both)/n,
      'answer_consistency':sum(r['consistent'] for r in flags)/n,
      'answer_correct_given_both':sum(r['answer_correct'] for r in both)/len(both) if both else None,
      'not_derivable_from_strict_neighbors':sum(not r['target_derivable_from_strict_neighbors'] for r in flags),
      'reference_equals_event':sum(r['reference_equals_event'] for r in flags),
      'annotation_target_mismatches':sum(not r['gold_matches_annotation_operation'] for r in flags)}
    for arm in 'ABC':
        log=read(SIS/f'runs/arm_{arm}/train_log.jsonl')
        rel=[r for r in log if r['task'] in {'first_after','last_before','next_downbeat','previous_downbeat','nearest_downbeat'}]
        result[arm]={'updates':len(log),'relational':len(rel),'tracking':sum(r['task'] in {'beat_list','downbeat_list','joint_list'} for r in log), 'tempo_and_meter':sum(r['task'] in {'overall_tempo','beats_per_complete_bar'} for r in log),
          'tokens':sum(r['target_tokens'] for r in log),'clipped_fraction':sum(r['grad_norm']>1 for r in log)/len(log),
          'mean_relational_answer_loss':statistics.mean(r['ans_loss'] for r in rel)}
    dump(OUT/'historical_verification.json',result)
    return result
def audit_matched():
    events=read(OUT/'matched_crop_events.jsonl'); rel=read(REL)
    lookup={(r['recording_id'],int(r['start_frame']),float(r['duration_s'])):r for r in events}
    flags=[]
    for r in rel:
        key=(r['recording_id'],int(r['start_frame']),float(r['duration_s']))
        e=lookup[key]; ref=float(r['reference_time_s']); beat=r['task'] in ('first_after','last_before')
        out={'example_id':r['example_id'],'recording_id':r['recording_id']}
        for source in ('gt','native','o2'):
            vals=e[source+('_beats_s' if beat else '_downbeats_s')]
            prev=max((float(v) for v in vals if v<ref-1e-6),default=None)
            nxt=min((float(v) for v in vals if v>ref+1e-6),default=None)
            gold=r['target_frames'] if beat else r['target_downbeat_frames']
            gp=fmt(max((f for f in gold if f/50<ref-1e-6),default=None))
            gn=fmt(min((f for f in gold if f/50>ref+1e-6),default=None))
            out[source]=equal(prev,gp) and equal(nxt,gn)
        flags.append(out)
    (OUT/'matched_neighbor_audit.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in flags))
    dump(OUT/'matched_neighbor_summary.json',{'n':len(flags),**{k:statistics.mean(x[k] for x in flags) for k in ('gt','native','o2')}})
def audit_training_targets():
    from scripts.build_sis_manifests import load_crop_events
    rows=read(SIS/'manifests/train_arm_C.jsonl'); flags=[]
    for r in rows:
        if r['task'] not in ('first_after','last_before','next_downbeat','previous_downbeat','nearest_downbeat'):continue
        beats,db=load_crop_events(r['annotation_path'],int(r['start_frame']),float(r['duration_s']))
        vals=beats if r['task'] in ('first_after','last_before') else db
        ref=float(r['reference_time_s']); prev=max((f/50 for f in vals if f/50<ref-1e-6),default=None)
        nxt=min((f/50 for f in vals if f/50>ref+1e-6),default=None)
        task=r['task']; gold=number(r['target_response'])
        derived=nxt if task in ('first_after','next_downbeat') else prev if task in ('last_before','previous_downbeat') else min((v for v in (prev,nxt) if v is not None),key=lambda v:(abs(v-ref),v),default=None)
        expected_full=min((f/50 for f in vals),key=lambda v:(abs(v-ref),v),default=None) if task=='nearest_downbeat' else derived
        kind='BEAT' if task in ('first_after','last_before') else 'DOWNBEAT'
        try: fields_ok=equal(field(r['target_interm'],'PREVIOUS_'+kind),prev,1e-8) and equal(field(r['target_interm'],'NEXT_'+kind),nxt,1e-8)
        except ValueError: fields_ok=False
        flags.append({'example_id':r.get('example_id'),'recording_id':r['recording_id'],'task':task,
          'reference_equals_event':any(abs(f/50-ref)<1e-6 for f in vals),
          'reference_on_frame':abs(ref*50-round(ref*50))<1e-6,
          'nearest_tie':task=='nearest_downbeat' and len(vals)>1 and sum(abs(abs(f/50-ref)-min(abs(z/50-ref) for z in vals))<1e-8 for f in vals)>1,
          'gold':gold,'strict_neighbor_answer':derived,'annotation_operation_answer':expected_full,
          'annotation_difference_ms':abs(expected_full-gold)*1000 if expected_full is not None and gold is not None else None,
          'strict_neighbors_derive_target':equal(derived,gold,1e-8),'full_operation_matches':equal(expected_full,gold,1e-8),
          'intermediate_matches_annotations':fields_ok})
    (OUT/'training_target_audit.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in flags))
    dump(OUT/'training_target_summary.json',{'n':len(flags),**{k:sum(x[k] for x in flags) for k in ('reference_equals_event','strict_neighbors_derive_target','full_operation_matches','intermediate_matches_annotations')}})
def f1(pred,gold,tol):
    p=sorted(pred); g=sorted(gold); i=j=m=0; err=0.
    while i<len(p) and j<len(g):
        if abs(p[i]-g[j])<=tol+1e-8: m+=1; err+=abs(p[i]-g[j]); i+=1;j+=1
        elif p[i]<g[j]: i+=1
        else: j+=1
    return {'f1':2*m/(len(p)+len(g)) if p or g else 1.,'precision':m/len(p) if p else 0.,
      'recall':m/len(g) if g else 0.,'matched':m,'error_sum':err,'pred':len(p),'gold':len(g)}
def bootstrap(values,seed=7):
    if not values:return None
    rng=random.Random(seed); means=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(2000))
    return [means[49],means[1949]]
def trajectory():
    manifest=read(OUT/'diagnostic.jsonl'); result={}
    for path in sorted((OUT/'trajectories').glob('*.jsonl')):
        rows=read(path); per=collections.defaultdict(list)
        for p in rows:
            row=manifest[p['index']]['row']; task=p['task']; text=p['text']
            if task in ('beat_list','downbeat_list','joint_list'):
                from summarize import event_score
                extended,counts=event_score(row,p)
                for k,v in extended.items():per['extended_'+task+'_'+k].append(v)
                for k,v in counts.items():
                    if v['matches']:per['timing_'+task+'_'+k].append(v['error_sum_ms']/v['matches'])
                dur=float(row['duration_s']); hz=50
                if task=='joint_list':
                    parsed=__import__('beatllm.evaluation.parsing',fromlist=['parse_joint_events']).parse_joint_events(text,duration_s=dur,eos=p['eos'])
                    pred=[f/hz for f in parsed.recoverable_beats]; db=[f/hz for f in parsed.recoverable_downbeats]
                    gold=[f/hz for f in row['target_frames']]; gd=[f/hz for f in row['target_downbeat_frames']]
                    per['joint_beat_50'].append(f1(pred,gold,.05)['f1']); per['joint_downbeat_50'].append(f1(db,gd,.05)['f1'])
                    per['valid'].append(float(parsed.strict_valid))
                else:
                    parsed=__import__('beatllm.evaluation.parsing',fromlist=['parse_timestamp_list']).parse_timestamp_list(text,duration_s=dur,eos=p['eos'])
                    pred=[f/hz for f in parsed.recoverable_frames]; gold=[f/hz for f in row['target_frames']]
                    if task=='downbeat_list': gold=[f/hz for f in row['target_downbeat_frames']]
                    for tol in (.02,.05,.07): per[task+'_'+str(round(tol*1000))].append(f1(pred,gold,tol)['f1'])
                    per['valid'].append(float(parsed.strict_valid))
            elif task in ('overall_tempo','beats_per_complete_bar'):
                from summarize import other_score
                met,_=other_score(row,p)
                for k,v in met.items():per[task+'_'+k].append(v)
            elif p['panel']=='relational':
                try: ans=field(text,'ANSWER') if p['mode']!='direct' else number(text); valid=p['eos']
                except ValueError: ans=None;valid=False
                per['relational_accuracy'].append(float(valid and equal(ans,number(row['target_response']))))
                per['valid'].append(float(valid))
                if p['mode']=='structured_C':
                    kind='BEAT' if task in ('first_after','last_before') else 'DOWNBEAT'
                    frames=row['target_frames'] if kind=='BEAT' else row['target_downbeat_frames']; ref=float(row['reference_time_s'])
                    prev=fmt(max((f for f in frames if f/50<ref-1e-6),default=None)); nxt=fmt(min((f for f in frames if f/50>ref+1e-6),default=None))
                    try: ok=equal(field(text,'PREVIOUS_'+kind),prev) and equal(field(text,'NEXT_'+kind),nxt)
                    except ValueError: ok=False
                    per['both_neighbors'].append(float(ok))
            per['truncated'].append(float(p['truncated']))
        result[path.stem]={'rows':len(rows),'means':{k:{'n':len(v),'mean':statistics.mean(v)} for k,v in per.items()}}
    dump(OUT/'trajectory_summary.json',result)
if __name__=='__main__':
    summarize_history(); audit_matched(); audit_training_targets(); trajectory()
