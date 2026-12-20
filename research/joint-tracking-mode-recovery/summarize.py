"""Rebuild paired recording-level results from raw predictions."""
import collections,json,statistics
from data import *
from score import *
def mean(xs):return statistics.mean(xs) if xs else None
def main():
    rows=read(OUT/'manifest.jsonl');refs=references(rows);byid={r['id']:r for r in rows}
    write(OUT/'references.jsonl',[{'id':k,'events':v} for k,v in refs.items()])
    historical={(r['id'],r['task']):r['prediction'] for r in read(OUT/'historical_standalone.jsonl')}
    if (OUT/'standalone_0.jsonl').exists():
        for r in read(OUT/'standalone_0.jsonl'):historical[r['id'],r['task']]=r
    guidance={r['id']:r for r in read(OUT/'guidance_0.jsonl')} if (OUT/'guidance_0.jsonl').exists() else {}
    fresh={r['id']:r for r in read(OUT/'original_0.jsonl')} if (OUT/'original_0.jsonl').exists() else {}
    results=[]
    def add(e,condition,events,valid,eos,perm=False,cut=None,cost=None,task='joint_list'):
        gold=refs[e['id']]
        if cut is not None:
            events=[(t,k) for t,k in events if t>=cut-1e-8];gold=[(t,k) for t,k in gold if t>=cut-1e-8]
        m=metric(events,gold,task,e['duration_s'])
        cl=classify(events,gold,valid,eos)
        for k in list(m):
            if k.endswith(('_f20','_f50','_f70')) and '_frame_' not in k:
                m[k.replace('_f','_strict_f')]=m[k] if valid else 0.
        results.append({'id':e['id'],'recording_id':e['recording_id'],'duration_s':e['duration_s'],
            'condition':condition,'parsing':'permissive' if perm else 'canonical','metrics':m,
            'classification':cl,'valid':valid,'recoverable':bool(events or valid),'eos':eos,'cost':cost or {}})
    for e in rows:
        dur=e['duration_s'];p=e['original']
        for permissive in (False,True):
            ev,valid=parse(p['text'],dur,'joint_list',p['eos'],permissive)
            add(e,'original',ev,valid,p['eos'],permissive,cost={k:p.get(k) for k in ('input_tokens','generation_tokens','latency_s')})
            add(e,'original_suffix',ev,valid,p['eos'],permissive,cut=2.)
            if e['id'] in fresh:
                fp=fresh[e['id']];fe,fv=parse(fp['text'],dur,'joint_list',fp['eos'],permissive)
                add(e,'fresh_original',fe,fv,fp['eos'],permissive,
                    cost={k:fp.get(k) for k in ('input_tokens','generated_tokens','amortized_latency_s','batch_latency_s')})
                add(e,'fresh_original_suffix',fe,fv,fp['eos'],permissive,cut=2.)

            native=e['native'];ev=sorted([(v/50,'DB' if v in set(native['downbeat_frames']) else 'B') for v in sorted(set(native['beat_frames'])|set(native['downbeat_frames']))])
            add(e,'native_viterbi',ev,True,True,permissive)
            if e['id'] in guidance:
                p=guidance[e['id']];ev,valid=parse(p['text'],dur,'joint_list',p['eos'],permissive)
                add(e,'guidance',ev,valid,p['eos'],permissive,cost={k:p.get(k) for k in ('input_tokens','generated_tokens','amortized_latency_s','batch_latency_s')})
            if all((e['id'],t) in historical for t in ('beat_list','downbeat_list')):
                b=historical[e['id'],'beat_list'];d=historical[e['id'],'downbeat_list']
                be,bv=parse(b['text'],dur,'beat_list',b['eos'],permissive)
                add(e,'standalone_beat',be,bv,b['eos'],permissive,task='beat_list',
                    cost={k:b.get(k) for k in ('input_tokens','generation_tokens','generated_tokens','latency_s','amortized_latency_s')})
                de,dv=parse(d['text'],dur,'downbeat_list',d['eos'],permissive)
                add(e,'standalone_downbeat',de,dv,d['eos'],permissive,task='downbeat_list',
                    cost={k:d.get(k) for k in ('input_tokens','generation_tokens','generated_tokens','latency_s','amortized_latency_s')})
                ev=combine([t for t,k in be],[t for t,k in de])
                cost={'input_tokens':sum(x.get('input_tokens',0) or 0 for x in (b,d)),
                  'generated_tokens':sum(x.get('generated_tokens',x.get('generation_tokens',0)) or 0 for x in (b,d)),
                  'latency_s':sum(x.get('latency_s',x.get('amortized_latency_s',0)) or 0 for x in (b,d))}
                add(e,'combined',ev,bv and dv,b['eos'] and d['eos'],permissive,cost=cost)
                add(e,'combined_suffix',ev,bv and dv,b['eos'] and d['eos'],permissive,cut=2.)
    for name in ('prefix.jsonl','prefix_controls.jsonl'):
        if not (OUT/name).exists():continue
        for p in read(OUT/name):
            e=byid[p['id']];d=e['duration_s']
            for permissive in (False,True):
                ev,valid=parse(p['suffix_text'],d,'joint_list',p['eos'],permissive)
                tag='prefix_'+p['condition']+'_'+p['audio']
                add(e,tag+'_suffix',ev,valid,p['eos'],permissive,cut=p['cut_s'],
                    cost={k:p.get(k) for k in ('input_tokens','generated_tokens','amortized_latency_s','batch_latency_s')})
                full,fv=parse(p['full_text'],d,'joint_list',p['eos'],permissive)
                add(e,tag+'_full',full,fv,p['eos'],permissive)
    for mode in ('full','local'):
        path=OUT/f'segments_{mode}.jsonl'
        if not path.exists():continue
        from segments import windows
        grouped=collections.defaultdict(list)
        for p in read(path):grouped[p['id']].append(p)
        for ident,parts in grouped.items():
            e=byid[ident]
            if len(parts)!=len(windows(e['duration_s'])):continue
            events=sorted((t,k) for p in parts for t,k in p['events'])
            valid=all(parse(p['text'],p['end'] if mode=='full' else p['end']-p['start'],'joint_list',p['eos'])[1] for p in parts)
            add(e,'segments_'+mode,events,valid,all(p['eos'] for p in parts),
                cost={'input_tokens':sum(p['input_tokens'] for p in parts),
                  'generated_tokens':sum(p['generated_tokens'] for p in parts),
                  'amortized_latency_s':sum(p['amortized_latency_s'] for p in parts)})
    write(OUT/'recording_scores.jsonl',results)
    groups=collections.defaultdict(list)
    for r in results:groups[r['condition'],r['parsing'],r['duration_s']].append(r)
    summary={};paired={}
    for (cond,par,d),rs in groups.items():
        key=f'{cond}|{par}|{d}';metrics={}
        for k in rs[0]['metrics']:
            v=[r['metrics'][k] for r in rs if r['metrics'][k] is not None and not isinstance(r['metrics'][k],list)]
            if v:metrics[k]=mean(v)
        for k in rs[0]['metrics']:
            if '_counts' in k:
                v=[r['metrics'][k] for r in rs];n,p,g,err=[sum(x[i] for x in v) for i in range(4)]
                metrics[k]={'matches':n,'predicted':p,'reference':g,'precision':n/p if p else 0,'recall':n/g if g else 0,'timing_mae_ms':err/n if n else None}
        summary[key]={'n':len(rs),'metrics':metrics,'valid_rate':mean([r['valid'] for r in rs]),
          'eos_rate':mean([r['eos'] for r in rs]),'recoverable_rate':mean([r['recoverable'] for r in rs]),
          'cost':{k:mean([r['cost'][k] for r in rs if isinstance(r['cost'].get(k),(int,float))])
            for k in sorted({k for r in rs for k in r['cost']})},'error_rates':{k:mean([r['classification'][k] for r in rs]) for k in rs[0]['classification']}}
        base=('fresh_original' if cond=='guidance' and fresh else 'fresh_original_suffix' if cond.startswith('prefix_') and cond.endswith('_suffix') else
              'fresh_original' if cond.startswith('prefix_') else 'original_suffix' if cond.endswith('_suffix') else 'original')
        if cond in ('original','original_suffix','fresh_original','fresh_original_suffix'):continue
        base_rows={r['recording_id']:r for r in groups.get((base,par,d),[])}
        delta={}
        for k in ('beat_f20','beat_f50','beat_f70','downbeat_f20','downbeat_f50','downbeat_f70'):
            vals=[r['metrics'][k]-base_rows[r['recording_id']]['metrics'][k] for r in rs if r['recording_id'] in base_rows and k in r['metrics'] and k in base_rows[r['recording_id']]['metrics']]
            if vals:delta[k]={'n':len(vals),'difference':mean(vals),'ci95':bootstrap(vals)}
        paired[key]=delta
    for name,obj in [('summary.json',summary),('paired.json',paired)]:
        (OUT/name).write_text(json.dumps(obj,indent=2)+'\n')
if __name__=='__main__':main()
