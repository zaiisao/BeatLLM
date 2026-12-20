"""Continuous-input evidence and autoregressive prefix interventions. No weight updates."""
import argparse,json,math,re
from common import *
from bundles import enrich,read
from gradients import targets,clear_rope
from analyze import number,field,equal,fmt,f1
from scripts.build_sis_manifests import fmt_list,fmt_one
from beatllm.evaluation.parsing import parse_joint_events

def neighbors(r,vals=None):
    beat=r['task'] in ('first_after','last_before')
    ev=vals if vals is not None else (r['beats'] if beat else r['downbeats'])
    ref=float(r['reference_time_s'])
    return max((f for f in ev if f/50<ref-1e-6),default=None),min((f for f in ev if f/50>ref+1e-6),default=None)
def answer(task,ref,prev,nxt):
    if task in ('first_after','next_downbeat'):return nxt
    if task in ('last_before','previous_downbeat'):return prev
    return min((x for x in (prev,nxt) if x is not None),key=lambda f:(abs(f/50-ref),f),default=None)
def evidence(r,mode,alter=False):
    beat=r['task'] in ('first_after','last_before'); ev=list(r['beats'] if beat else r['downbeats'])
    prev,nxt=neighbors(r,ev);ref=float(r['reference_time_s'])
    if alter:
        # Shift a relevant neighbor by at least 120 ms without crossing the reference or crop boundary.
        relevant=answer(r['task'],ref,prev,nxt)
        def shift(f,side):
            if f is None:return None
            for d in (10,-10,15,-15):
                z=f+d
                if 0<=z<round(float(r['duration_s'])*50) and ((z/50<ref-1e-6) if side=='prev' else (z/50>ref+1e-6)) and z not in ev:return z
            return f
        if relevant is not None:
            if relevant==prev:prev=shift(prev,'prev')
            if relevant==nxt:nxt=shift(nxt,'next')
            ev=sorted(set([x for x in ev if x!=relevant]+[v for v in (prev,nxt) if v is not None]))
    kind='BEAT' if beat else 'DOWNBEAT'
    if mode=='structured_C':
        prefix=f'PREVIOUS_{kind}: {fmt_one(prev)}\nNEXT_{kind}: {fmt_one(nxt)}\nANSWER: '
    elif r['task']=='nearest_downbeat':
        prefix=f'DOWNBEATS: {fmt_list(ev)}\nPREVIOUS_DOWNBEAT: {fmt_one(prev)}\nNEXT_DOWNBEAT: {fmt_one(nxt)}\nANSWER: '
    else:
        label='AFTER_REFERENCE' if r['task'] in ('first_after','next_downbeat') else 'BEFORE_REFERENCE'
        filt=[f for f in ev if (f/50>ref+1e-6 if label=='AFTER_REFERENCE' else f/50<ref-1e-6)]
        prefix=f'{"BEATS" if beat else "DOWNBEATS"}: {fmt_list(ev)}\n{label}: {fmt_list(filt)}\nANSWER: '
    return prefix,fmt(answer(r['task'],ref,prev,nxt)),(prev,nxt)
def rel(model,b,cfg,rows,labels,out):
    for label in labels:
        restore(model.adapter,label)
        for r in rows:
            mode='structured_B' if label.startswith('B:') else 'structured_C'
            for cond,m,prefix,altered in [('direct','direct','',None),('structured_free',mode,'',None),
                ('oracle',mode,evidence(r,mode)[0],None),('altered',mode,*evidence(r,mode,True)[:1],True)]:
                key=(label,r['example_id'],cond)
                if key in out:continue
                clear_rope(b);g=generate_row(model,b,cfg,r,m,prefix,64 if m=='direct' else (384 if float(r['duration_s'])>=20 else 256) if m=='structured_B' else 96)
                raw=(prefix+g['text']).strip()
                try: ans=number(raw) if m=='direct' else field(raw,'ANSWER');valid=g['eos']
                except ValueError:ans=None;valid=False
                if m=='direct':structure_valid=valid
                else:
                    beat=r['task'] in ('first_after','last_before')
                    kind='BEAT' if beat else 'DOWNBEAT'
                    labels=(['PREVIOUS_'+kind,'NEXT_'+kind] if m=='structured_C' else
                            ['DOWNBEATS','PREVIOUS_DOWNBEAT','NEXT_DOWNBEAT'] if r['task']=='nearest_downbeat' else
                            ['BEATS' if beat else 'DOWNBEATS','AFTER_REFERENCE' if r['task'] in ('first_after','next_downbeat') else 'BEFORE_REFERENCE'])
                    structure_valid=valid and all(re.search(r'(?m)^'+x+r':\s*[^\n]+',raw) for x in labels)
                gold=number(r['target_response']); alt=number(evidence(r,mode,True)[1])
                rec={'label':label,'example_id':r['example_id'],'recording_id':r['recording_id'],'task':r['task'],
                  'duration_s':r['duration_s'],'condition':cond,'mode':m,'prefix':prefix,'raw':g['text'],'eos':g['eos'],
                  'truncated':g['truncated'],'valid':valid,'strict_format_valid':bool(structure_valid),'correct':valid and equal(ans,gold),'follows_altered':valid and equal(ans,alt),
                  'answer':ans,'gold':gold,'altered_answer':alt,'alteration_changes_answer':not equal(gold,alt,1e-8)}
                yield key,rec
def lines(text):
    return [(float(m[1]),m[2]) for l in text.splitlines() if (m:=re.fullmatch(r'\s*(\d+\.\d{2}):\s*(DB|B)\s*',l))]
def render(ev):return ''.join(f'{t:.2f}: {k}\n' for t,k in ev)
def tracking(model,b,cfg,rows,labels,out):
    for label in labels:
        restore(model.adapter,label)
        for r in rows:
            dur=float(r['duration_s']);gold=[(f/50,'DB' if f in set(r['target_downbeat_frames']) else 'B') for f in r['target_frames']]
            if len(gold)<5:continue
            clear_rope(b);base=generate_row(model,b,cfg,r,'direct');pred=lines(base['text'])
            for frac in (.2,.5,.8):
                ix=max(1,min(len(gold)-1,int(len(gold)*frac)));cut=gold[ix][0]
                correct=gold[:ix]; ordinary=[e for e in pred if e[0]<cut]
                variants={'ordinary':ordinary,'correct':correct,'omit':correct[:max(0,len(correct)-2)]+correct[max(0,len(correct)-1):] if len(correct)>1 else [],
                          'insert':sorted(correct+[((correct[-1][0]+cut)/2,'B')]),
                          'displace':correct[:-1]+[(max(0,correct[-1][0]-.12),correct[-1][1])]}
                for cond,ev in variants.items():
                    for budget_name,budget in [('short',32),('suffix',1200 if dur>=20 else 512)]:
                        key=(label,r['recording_id'],str(frac),cond,budget_name)
                        if key in out:continue
                        prefix=render(ev);clear_rope(b)
                        g=generate_row(model,b,cfg,r,'direct',prefix,budget)
                        new=[(t,k) for t,k in lines(g['text']) if t>=cut-1e-8]
                        suffix=gold[ix:];p=[t for t,k in new];gt=[t for t,k in suffix]
                        # Short segments use the same fixed first four target events across variants.
                        if budget_name=='short':
                            end=gold[min(len(gold)-1,ix+3)][0]
                            p=[t for t in p if t<=end+.05];gt=[t for t in gt if t<=end]
                        rec={'label':label,'recording_id':r['recording_id'],'duration_s':dur,'fraction':frac,'cut_s':cut,
                          'condition':cond,'budget':budget_name,'prefix':prefix,'raw':g['text'],'eos':g['eos'],
                          'truncated':g['truncated'],'beat':f1(p,gt,.05),
                          'downbeat':f1([t for t,k in new if k=='DB' and (budget_name!='short' or t<=end+.05)],
                            [t for t,k in suffix if k=='DB' and (budget_name!='short' or t<=end)],.05),
                          'continuation_events':new,'gold_suffix':suffix}
                        yield key,rec
def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['rel','tracking'],required=True)
    p.add_argument('--labels',nargs='+',default=['O2','B:250','C:250']);args=p.parse_args()
    panel=read(OUT/'diagnostic.jsonl');rows=[enrich(e['row']) for e in panel if e['panel']==('relational' if args.phase=='rel' else 'tracking') and (args.phase=='rel' or e['row']['task']=='joint_list')]
    if args.phase=='tracking':
        rows=[r for r in rows if float(r['duration_s']) in (5,30)]
    path=OUT/('evidence_interventions.jsonl' if args.phase=='rel' else 'prefix_interventions.jsonl')
    done=set()
    if path.exists():
        for rec in read(path):done.add(tuple(rec['_key']))
    model,a,b,cfg=setup();fn=rel if args.phase=='rel' else tracking
    with path.open('a') as f:
        for key,rec in fn(model,b,cfg,rows,args.labels,done):
            f.write(json.dumps({'_key':key,**rec})+'\n');f.flush();print(args.phase,key,flush=True)
if __name__=='__main__':main()
