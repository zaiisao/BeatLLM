"""Decide whether the prespecified prefix/combination evidence warrants resets."""
import json,statistics
from data import *
from score import parse,metric,combine,bootstrap
def f50(events,gold,d=30):return metric(events,gold,'joint_list',d)['beat_f50']
def main():
    rows={r['id']:r for r in read(OUT/'manifest.jsonl') if r['duration_s']==30}
    refs={r['id']:r['events'] for r in read(OUT/'references.jsonl') if r['id'] in rows}
    fresh={r['id']:r for r in read(OUT/'original_0.jsonl') if r['id'] in rows}
    allprefix=read(OUT/'prefix.jsonl') if (OUT/'prefix.jsonl').exists() else [r for i in (0,1) for r in read(OUT/f'prefix_part{i}.jsonl')]
    pre=[r for r in allprefix if r['id'] in rows]
    assert len([r for r in pre if r['condition']=='oracle'])==59
    st={(r['id'],r['task']):r['prediction'] for r in read(OUT/'historical_standalone.jsonl')}
    dif={'oracle_suffix':[],'self_suffix':[],'combined_full':[]}
    for ident,e in rows.items():
        base,_=parse(fresh[ident]['text'],30,'joint_list',fresh[ident]['eos'])
        gold=refs[ident];bg=[(t,k) for t,k in gold if t>=2];bs=[(t,k) for t,k in base if t>=2]
        for cond in ('oracle','self'):
            p=next(x for x in pre if x['id']==ident and x['condition']==cond)
            ev,_=parse(p['suffix_text'],30,'joint_list',p['eos'])
            dif[cond+'_suffix'].append(f50([(t,k) for t,k in ev if t>=2],bg)-f50(bs,bg))
        b,_=parse(st[ident,'beat_list']['text'],30,'beat_list');db,_=parse(st[ident,'downbeat_list']['text'],30,'downbeat_list')
        merged=combine([t for t,k in b],[t for t,k in db])
        dif['combined_full'].append(f50(merged,gold)-f50(base,gold))
    stats={k:{'mean':statistics.mean(v),'ci95':bootstrap(v),'n':len(v)} for k,v in dif.items()}
    # Resets are motivated by an oracle suffix gain and deployable combination gain.
    go=stats['oracle_suffix']['mean']>=.02 and stats['combined_full']['mean']>=.02
    (OUT/'segment_gate.json').write_text(json.dumps({'proceed':go,'rule':'Oracle suffix and deployable combination each improve 30s beat F50 by >=0.02; diagnostic gate only.', 'stats':stats},indent=2)+'\n')
if __name__=='__main__':main()
