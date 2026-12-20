"""Paired audio controls and standalone/joint consistency."""
import collections,statistics,json
from data import *
from score import *
def main():
    rows=read(OUT/'manifest.jsonl');by={e['id']:e for e in rows}
    st={(r['id'],r['task']):r['prediction'] for r in read(OUT/'historical_standalone.jsonl')}
    for r in read(OUT/'standalone_0.jsonl'):st[r['id'],r['task']]=r
    cons=[]
    for e in rows:
        d=e['duration_s'];ident=e['id']
        b,_=parse(st[ident,'beat_list']['text'],d,'beat_list')
        db,_=parse(st[ident,'downbeat_list']['text'],d,'downbeat_list')
        candidates={'original':e['original']}
        for name in ('guidance_0','original_0'):
            p=OUT/(name+'.jsonl')
            if p.exists():
                if name not in locals():pass
        cons.append({'id':ident,'duration_s':d,'standalone_beat':[t for t,k in b],
                     'standalone_downbeat':[t for t,k in db]})
    lookup={r['id']:r for r in cons};joint={'historical':{e['id']:e['original'] for e in rows}}
    for f in ('guidance_0','original_0'):
        joint[f]={r['id']:r for r in read(OUT/(f+'.jsonl'))}
    consistency={}
    for name,preds in joint.items():
        for d in (5,10,20,30):
            vals=[]
            for ident,p in preds.items():
                if by[ident]['duration_s']!=d:continue
                ev,_=parse(p['text'],d,'joint_list',p['eos']);q=lookup[ident]
                vals.append([match_seconds(q['standalone_beat'],[t for t,k in ev],.05).f1,
                   match_seconds(q['standalone_downbeat'],[t for t,k in ev if k=='DB'],.05).f1])
            consistency[name+'|'+str(d)]={'n':len(vals),'beat_f50':statistics.mean(v[0] for v in vals),
              'downbeat_f50':statistics.mean(v[1] for v in vals)}
    scores=read(OUT/'recording_scores.jsonl')
    idx={(r['id'],r['condition'],r['parsing']):r for r in scores}
    control={}
    for audio in ('zero','donor'):
        for cond in ('replay','self','format','oracle'):
            for part in ('suffix','full'):
                name=f'prefix_{cond}_{audio}_{part}';actual=f'prefix_{cond}_actual_{part}'
                pairs=[(r,idx[(r['id'],actual,'canonical')]) for r in scores if r['condition']==name and r['parsing']=='canonical' and (r['id'],actual,'canonical') in idx]
                if not pairs:continue
                control[name]={}
                for k in ('beat_f50','downbeat_f50'):
                    dif=[a['metrics'][k]-b['metrics'][k] for a,b in pairs]
                    control[name][k]={'n':len(dif),'difference':statistics.mean(dif),'ci95':bootstrap(dif)}
    (OUT/'diagnostics.json').write_text(json.dumps({'consistency':consistency,'audio_control_minus_actual':control},indent=2)+'\n')
if __name__=='__main__':main()
