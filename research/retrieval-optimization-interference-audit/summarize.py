"""Summarize completed audits with recording-clustered paired intervals."""
import collections,json,math,re,statistics
from functools import lru_cache
import numpy as np
from common import OUT
from bundles import read
from analyze import dump,number,field,equal,f1
from beatllm.evaluation.parsing import parse_timestamp_list,parse_joint_events
from beatllm.evaluation.metrics import match_events_frames
from beatllm.evaluation.continuous import match_seconds

@lru_cache(maxsize=1)
def continuous_refs():
    path=OUT/'continuous_references.jsonl'
    if not path.exists():return {}
    return {(r['recording_id'],int(r['start_frame']),float(r['duration_s'])):r for r in read(path)}
def event_score(r,p):
    task=r['task'];dur=float(r['duration_s']);text=p['text'];eos=p['eos']
    gold=r['target_frames'];db=r.get('target_downbeat_frames') or []
    if task=='joint_list':
        q=parse_joint_events(text,duration_s=dur,eos=eos)
        types={'beat':(gold,q.recoverable_beats),'downbeat':(db,q.recoverable_downbeats)}
        cont={'beat':[],'downbeat':[]}
        for line in text.splitlines():
            m=re.fullmatch(r'\s*(\d+\.\d{2}):\s*(B|DB)\s*',line)
            if m and 0<=float(m[1])<dur:
                cont['beat'].append(float(m[1]))
                if m[2]=='DB':cont['downbeat'].append(float(m[1]))
    else:
        q=parse_timestamp_list(text,duration_s=dur,eos=eos)
        kind='beat' if task=='beat_list' else 'downbeat'
        types={kind:(gold if kind=='beat' else db,q.recoverable_frames)}
        cont={kind:[float(x) for x in re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])',text) if 0<=float(x)<dur]}
    met={'valid':float(q.strict_valid),'truncated':float(p['truncated'])};counts={}
    for kind,(g,pr) in types.items():
        for ms in (20,50,70):
            z=match_events_frames(g,pr,int(ms/20))
            stem=f'{kind}_{ms}'
            met.update({stem+'_f1':z.f1,stem+'_precision':z.precision,stem+'_recall':z.recall})
            counts[stem]={'matches':z.matches,'predicted':z.n_predicted,'reference':z.n_reference,
                'error_sum_ms':sum(z.timing_errors_frames)*20}
            ref=continuous_refs().get((r['recording_id'],int(r['start_frame']),dur))
            truth=ref[kind+'s_s'] if ref else [v/50 for v in g]
            label='continuous' if ref else 'continuous_frame_reference'
            c=match_seconds(truth,cont[kind],ms/1000+1e-9)
            met[stem+'_'+label+'_f1']=c.f1
            counts[stem+'_'+label]={'matches':c.matches,'predicted':c.predicted,'reference':c.reference,'error_sum_ms':sum(c.errors_s)*1000}
    return met,counts
def answer_score(r,p):
    text=p['text'];mode=p['mode'];gold=r['target_response'];task=r['task']
    try:ans=number(text) if mode=='direct' else field(text,'ANSWER');complete=p['eos']
    except ValueError:ans=None;complete=False
    gt=number(gold);correct=complete and equal(ans,gt)
    # Historical permissive parsing can extract a number from incomplete text.
    from scripts.eval_sis_arm import parse_single_ts
    raw_ans=text if mode=='direct' else (re.search(r'ANSWER:\s*([^\n]+)',text).group(1) if re.search(r'ANSWER:\s*([^\n]+)',text) else '')
    _,pn,pv=parse_single_ts(raw_ans)
    permissive=(pn and gt is None) or (pv is not None and gt is not None and abs(pv-gt)<=.050001)
    met={'accuracy':float(correct),'exact':float(complete and equal(ans,gt,1e-8)),
         'permissive_accuracy':float(permissive),'answer_valid':float(complete),'valid':float(complete),'truncated':float(p['truncated'])}
    if mode!='direct':
        beat=task in ('first_after','last_before');ev=r['target_frames'] if beat else r['target_downbeat_frames']
        ref=float(r['reference_time_s']);prev=max((v/50 for v in ev if v/50<ref-1e-6),default=None)
        nxt=min((v/50 for v in ev if v/50>ref+1e-6),default=None);kind='BEAT' if beat else 'DOWNBEAT'
        try:
            if mode=='structured_C':
                aa=field(text,'PREVIOUS_'+kind);bb=field(text,'NEXT_'+kind)
                both=equal(aa,prev) and equal(bb,nxt)
                derived=bb if task in ('first_after','next_downbeat') else aa if task in ('last_before','previous_downbeat') else min((v for v in (aa,bb) if v is not None),key=lambda v:(abs(v-ref),v),default=None)
                met.update(previous=float(equal(aa,prev)),next=float(equal(bb,nxt)),both=float(both))
            else:
                name='BEATS' if beat else 'DOWNBEATS'
                def lst(label):
                    m=re.search(r'(?m)^'+label+r':[^\S\n]*([^\n]+)',text)
                    if not m:raise ValueError(label)
                    return [] if m[1].strip()=='NONE' else [number(x) for x in m[1].split(',')]
                pred=lst(name);gold_events=[v/50 for v in ev]
                met['intermediate_list_f1']=f1(pred,gold_events,.05)['f1']
                if task=='nearest_downbeat':
                    aa=field(text,'PREVIOUS_DOWNBEAT');bb=field(text,'NEXT_DOWNBEAT')
                    both=equal(aa,prev) and equal(bb,nxt)
                    derived=min(pred,key=lambda v:(abs(v-ref),v),default=None)
                else:
                    after=task in ('first_after','next_downbeat'); filt=lst('AFTER_REFERENCE' if after else 'BEFORE_REFERENCE')
                    gf=[v for v in gold_events if (v>ref+1e-6 if after else v<ref-1e-6)]
                    both=len(filt)==len(gf) and all(equal(a,b) for a,b in zip(sorted(filt),sorted(gf)))
                    derived=(min(filt) if after else max(filt)) if filt else None
            met['both']=float(both);met['answer_consistent']=float(complete and equal(ans,derived,1e-8))
            met['valid']=float(complete)
        except (ValueError,TypeError):
            met.update(both=0.,answer_consistent=0.,valid=0.)
            if mode=='structured_B':met['intermediate_list_f1']=0.
    return met,{}

def other_score(r,p):
    text=p['text'];target=r['target_response'];task=r['task']
    from scripts.score_qa import score
    correct,_=score(task,target,text)
    return {'accuracy':float(correct and p['eos']),'valid':float(p['eos']),'truncated':float(p['truncated'])},{}

def ci(v,seed=271127):
    v=np.asarray(v,float)
    if not len(v):return None
    rng=np.random.default_rng(seed);m=v[rng.integers(0,len(v),size=(2000,len(v)))].mean(1)
    return [float(np.quantile(m,.025)),float(np.quantile(m,.975))]
def aggregate(rows):
    keys=sorted({k for r in rows for k in r['metrics']});out={}
    for k in keys:
        by=collections.defaultdict(list)
        for r in rows:
            if k in r['metrics']:by[r['recording_id']].append(r['metrics'][k])
        vals=[statistics.mean(v) for v in by.values()]
        out[k]={'row_mean':statistics.mean(v for vs in by.values() for v in vs),'recording_macro':statistics.mean(vals),
                'recordings':len(vals),'rows':sum(map(len,by.values())),'macro_ci95':ci(vals)}
    counts=collections.defaultdict(collections.Counter)
    for r in rows:
        for k,v in r['counts'].items():counts[k].update(v)
    pooled={}
    for k,c in counts.items():
        m=c['matches'];n=c['predicted'];g=c['reference']
        pooled[k]={'precision':m/n if n else 0,'recall':m/g if g else 0,'f1':2*m/(n+g) if n+g else 1,
                   'matched_timing_mae_ms':c['error_sum_ms']/m if m else None,**dict(c)}
    eligible=[r for r in rows if 'both' in r['metrics']]
    conditional={}
    for flag in (0,1):
        sub=[r for r in eligible if r['metrics']['both']==flag]
        if sub:conditional[str(flag)]={'n':len(sub),'answer_accuracy':statistics.mean(r['metrics']['accuracy'] for r in sub)}
    return {'metrics':out,'pooled_event_counts':pooled,'answer_given_intermediates':conditional}
def full():
    manifest=read(OUT/'full_manifest.jsonl');files=sorted((OUT/'full_predictions').glob('*.jsonl')) if (OUT/'full_predictions').exists() else []
    allrows={};summary={}
    for path in files:
        preds=read(path);rows=[]
        for p in preds:
            e=manifest[p['index']];r=e['row'];task=r['task']
            if task in ('beat_list','downbeat_list','joint_list'):m,c=event_score(r,p)
            elif e['panel']=='relational':m,c=answer_score(r,p)
            else:m,c=other_score(r,p)
            rows.append({'index':p['index'],'recording_id':r['recording_id'],'duration':r['duration_s'],
              'corpus':r['corpus'],'task':task,'panel':e['panel'],'held_out':r.get('held_out_formulation'),
              'metrics':m,'counts':c})
        # Individual-versus-joint consistency on matched crops.
        bycrop={}
        for p in preds:
            r=manifest[p['index']]['row'];task=r['task']
            if task in ('beat_list','downbeat_list','joint_list'):
                k=(r['recording_id'],r['start_frame'],r['duration_s']);bycrop.setdefault(k,{})[task]=(r,p)
        consistency=[]
        for k,v in bycrop.items():
            if not all(x in v for x in ('beat_list','downbeat_list','joint_list')):continue
            r,p=v['joint_list'];j=parse_joint_events(p['text'],duration_s=float(r['duration_s']),eos=p['eos'])
            d={}
            for task,frames in [('beat_list',j.recoverable_beats),('downbeat_list',j.recoverable_downbeats)]:
                rr,pp=v[task];q=parse_timestamp_list(pp['text'],duration_s=float(rr['duration_s']),eos=pp['eos'])
                d[task+'_joint_consistency']=match_events_frames(frames,q.recoverable_frames,2).f1
            consistency.append({'recording_id':k[0],'metrics':d,'counts':{}})
        allrows[path.stem]=rows
        groups=collections.defaultdict(list)
        for r in rows:
            for g in ('all','task:'+r['task'],'duration:'+str(r['duration']),'corpus:'+r['corpus'],
                      'panel:'+r['panel'],'panel_task:'+r['panel']+'|'+r['task'],'duration_task:'+str(r['duration'])+'|'+r['task'],'corpus_task:'+r['corpus']+'|'+r['task'],'formulation:'+str(r['held_out'])):groups[g].append(r)
        summary[path.stem]={'groups':{g:aggregate(v) for g,v in groups.items()},'consistency':aggregate(consistency) if consistency else None}
    base=allrows.get('O2_direct',[]);base={r['index']:r for r in base};paired={}
    for name,rows in allrows.items():
        if name=='O2_direct':continue
        delta=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in rows:
            b=base.get(r['index'])
            if not b:continue
            for k in set(r['metrics'])&set(b['metrics']):
                gs=[r['task']+'|'+k,'panel:'+r['panel']+'|'+r['task']+'|'+k]
                if r['panel']=='relational':gs.append('panel:relational|'+k)
                for group in gs:delta[group][r['recording_id']].append(r['metrics'][k]-b['metrics'][k])
        paired[name]={}
        for k,rec in delta.items():
            v=[statistics.mean(x) for x in rec.values()]
            paired[name][k]={'recordings':len(v),'difference':statistics.mean(v),'ci95':ci(v)}
    contrasts={}
    for name,rows in allrows.items():
        arm=name[0]
        if arm not in 'ABC' or '_250_' in name or name.startswith('O2'):continue
        reference=arm+'_250_'+name.split('_',2)[-1]
        if reference not in allrows:continue
        ref={r['index']:r for r in allrows[reference]};delta=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in rows:
            b=ref.get(r['index'])
            if not b:continue
            for k in set(r['metrics'])&set(b['metrics']):
                gs=[r['task']+'|'+k,'panel:'+r['panel']+'|'+r['task']+'|'+k]
                if r['panel']=='relational':gs.append('panel:relational|'+k)
                for group in gs:delta[group][r['recording_id']].append(r['metrics'][k]-b['metrics'][k])
        contrasts[name+' minus '+reference]={k:{'recordings':len(v),'difference':statistics.mean(statistics.mean(x) for x in v.values()),
          'ci95':ci([statistics.mean(x) for x in v.values()])} for k,v in delta.items()}
    dump(OUT/'full_summary.json',summary);dump(OUT/'full_paired.json',paired);dump(OUT/'full_contrasts.json',contrasts)
def diagnostics():
    out={}
    for name in ('gradient_alignment','temporary_updates','evidence_interventions','prefix_interventions','representation_results'):
        path=OUT/(name+'.jsonl')
        if not path.exists():continue
        rows=read(path);groups=collections.defaultdict(list)
        if name=='gradient_alignment':
            for r in rows:groups[r['label']].append(r)
            result={}
            for label,rs in groups.items():
                comp={}
                for c in rs[0]['components']:
                    pairs={}
                    for pair in rs[0]['components'][c]['pairs']:
                        vals=[r['components'][c]['pairs'][pair]['cosine'] for r in rs]
                        vals=[v for v in vals if v is not None]
                        if vals:pairs[pair]={'mean_cosine':statistics.mean(vals),'ci95':ci(vals),'negative_fraction':sum(v<0 for v in vals)/len(vals)}
                    comp[c]=pairs
                result[label]={'recordings':len(rs),'pairs':comp}
            out[name]=result
        elif name=='temporary_updates':
            baseline={r['label']:r['losses'] for r in rows if r['direction']=='none'}
            result=[]
            for r in rows:
                if r['direction']=='none':continue
                b=baseline[r['label']];ds={}
                for k in b[0]:
                    v=[x[k]-y[k] for x,y in zip(r['losses'],b)]
                    ds[k]={'mean_delta':statistics.mean(v),'ci95':ci(v)}
                result.append({k:r[k] for k in ('label','task','direction','preclip_norm','restored')}|{'loss_delta':ds})
            out[name]=result
        elif name=='evidence_interventions':
            for r in rows:groups[r['label']+'|'+r['condition']].append(r)
            out[name]={k:{'n':len(v),'accuracy':statistics.mean(x['correct'] for x in v),
              'follows_altered':statistics.mean(x['follows_altered'] for x in v),'truncated':statistics.mean(x['truncated'] for x in v)} for k,v in groups.items()}
        elif name=='prefix_interventions':
            for r in rows:groups['|'.join(str(r[k]) for k in ('label','condition','budget','fraction'))].append(r)
            out[name]={k:{'n':len(v),'beat_f1':statistics.mean(x['beat']['f1'] for x in v),
                        'downbeat_f1':statistics.mean(x['downbeat']['f1'] for x in v)} for k,v in groups.items()}
        else:out[name]={'rows':len(rows),'source':str(path)}
    dump(OUT/'diagnostic_summary.json',out)
if __name__=='__main__':full();diagnostics()
