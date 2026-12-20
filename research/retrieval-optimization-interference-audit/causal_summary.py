"""Paired causal contrasts and intermediate dependency summaries."""
import collections,json,statistics
from common import OUT
from bundles import read,enrich
from analyze import field,number,equal,dump
from summarize import ci
from interventions import neighbors,answer
from scripts.build_sis_manifests import fmt_one
from tracking_errors import align
def paired(a,b):
    ids=sorted(set(a)&set(b));v=[statistics.mean(a[i])-statistics.mean(b[i]) for i in ids]
    return {'recordings':len(v),'difference':statistics.mean(v) if v else None,'ci95':ci(v)}
def main():
    result={}
    manifest={r['example_id']:enrich(r) for x in read(OUT/'diagnostic.jsonl') if x['panel']=='relational' for r in [x['row']]}
    ep=OUT/'evidence_interventions.jsonl'
    if ep.exists():
        groups=collections.defaultdict(list)
        for p in read(ep):
            r=manifest[p['example_id']];groups[p['label'],p['condition']].append(p)
        summary={}
        for key,rows in groups.items():
            rec=collections.defaultdict(list);both=correct_given_both=following_wrong=wrong_given_correct=0
            for p in rows:
                rec[p['recording_id']].append(float(p['correct']))
                if p['condition']!='structured_free':continue
                r=manifest[p['example_id']];beat=r['task'] in ('first_after','last_before');kind='BEAT' if beat else 'DOWNBEAT'
                try:
                    a=field(p['raw'],'PREVIOUS_'+kind);b=field(p['raw'],'NEXT_'+kind)
                    gp,gn=neighbors(r);ok=equal(a,None if gp is None else gp/50) and equal(b,None if gn is None else gn/50)
                    d=answer(r['task'],float(r['reference_time_s']),None if a is None else round(a*50),None if b is None else round(b*50))
                    follows=equal(p['answer'],None if d is None else d/50)
                    both+=ok;correct_given_both+=ok and p['correct'];following_wrong+=not ok and follows;wrong_given_correct+=ok and not p['correct']
                except ValueError:pass
            changed=[p for p in rows if p['alteration_changes_answer']]
            summary['|'.join(key)]={'n':len(rows),'accuracy':statistics.mean(p['correct'] for p in rows),
              'changed_evidence_n':len(changed),'follows_altered_when_changed':statistics.mean(p['follows_altered'] for p in changed) if changed else None,
              'both_neighbors':both if key[1]=='structured_free' else None,'correct_and_both':correct_given_both,
              'follows_wrong_intermediates':following_wrong,'wrong_answer_given_correct_intermediates':wrong_given_correct}
        contrasts={}
        for (l,c),rows in groups.items():
            if c=='direct':continue
            base=groups.get((l,'direct'),[])
            def by(rs):
                d=collections.defaultdict(list)
                for p in rs:d[p['recording_id']].append(float(p['correct']))
                return d
            contrasts[l+'|'+c+'-direct']=paired(by(rows),by(base))
        result['evidence']={'groups':summary,'paired':contrasts}
    pp=OUT/'prefix_interventions.jsonl'
    if pp.exists():
        groups=collections.defaultdict(list)
        for p in read(pp):groups[(p['label'],p['fraction'],p['budget'],p['condition'])].append(p)
        result['prefix']={}
        for (label,frac,budget,cond),rows in groups.items():
            base=groups.get((label,frac,budget,'correct'),[])
            def by(rs,k):
                d=collections.defaultdict(list)
                for p in rs:d[p['recording_id']].append(p[k]['f1'])
                return d
            result['prefix'][f'{label}|{frac}|{budget}|{cond}']={k:paired(by(rows,k),by(base,k)) for k in ('beat','downbeat')}
    if pp.exists():
        recovery=collections.defaultdict(list)
        for p in read(pp):
            pred=p['continuation_events'];gold=p['gold_suffix'];pairs=align(gold,pred,.05)
            recovery[(p['label'],p['condition'],p['budget'])].append({
              'first_match_index':min((j for i,j in pairs),default=None),
              'first_correct':any(i==j==0 and gold[i][1]==pred[j][1] for i,j in pairs),
              'first_four_correct':sum(i==j and gold[i][1]==pred[j][1] and j<4 for i,j in pairs)/max(1,min(4,len(gold)))})
        result['prefix_recovery']={'|'.join(k):{'n':len(v),'first_correct':statistics.mean(x['first_correct'] for x in v),
          'first_four_correct':statistics.mean(x['first_four_correct'] for x in v),
          'no_recovery':sum(x['first_match_index'] is None for x in v),
          'mean_events_until_first_match':statistics.mean(x['first_match_index'] for x in v if x['first_match_index'] is not None) if any(x['first_match_index'] is not None for x in v) else None} for k,v in recovery.items()}
    tp=OUT/'teacher_forced.jsonl'
    if tp.exists():
        d=collections.defaultdict(list)
        for p in read(tp):d[p['label']].append(p)
        result['teacher_forced']={k:{'n':len(v),'intermediate_loss':statistics.mean(p['intermediate_loss'] for p in v),
            'answer_loss':statistics.mean(p['answer_loss'] for p in v)} for k,v in d.items()}
    fp=OUT/'functional_generation.jsonl'
    if fp.exists():
        d=collections.defaultdict(list)
        for p in read(fp):d[(p['label'],p['task'],p['direction'],p['readout'],p['mode'])].append(p)
        result['functional_generation']={'|'.join(k):{'n':len(v),'means':{m:statistics.mean(x['metrics'][m] for x in v) for m in v[0]['metrics']}} for k,v in d.items()}
    dump(OUT/'causal_summary.json',result)
if __name__=='__main__':main()
