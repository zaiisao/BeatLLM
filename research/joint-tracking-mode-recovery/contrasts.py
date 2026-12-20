"""Recording-paired contrasts and deployability checks for completed conditions."""
import collections,statistics,json
from data import *
from score import bootstrap
def main():
    scores=read(OUT/'recording_scores.jsonl');idx={(r['id'],r['condition'],r['parsing']):r for r in scores}
    pairs=[('guidance','fresh_original'),('combined','original'),('native_viterbi','original'),
      ('segments_full','fresh_original'),('segments_local','fresh_original'),('segments_local','segments_full')]
    for c in ('replay','self','format','oracle'):
        pairs.extend([(f'prefix_{c}_actual_suffix','fresh_original_suffix'),(f'prefix_{c}_actual_full','fresh_original')])
    pairs.extend([('segments_full','prefix_self_actual_full'),('segments_local','prefix_self_actual_full')])
    out={}
    for a,b in pairs:
        for d in (5,10,20,30):
            for parsing in ('canonical','permissive'):
                rows=[r for r in scores if r['condition']==a and r['duration_s']==d and r['parsing']==parsing
                      and (r['id'],b,parsing) in idx]
                if not rows:continue
                z={}
                for k in ('beat_f20','beat_f50','beat_f70','downbeat_f20','downbeat_f50','downbeat_f70',
                          'beat_strict_f50','downbeat_strict_f50'):
                    vals=[r['metrics'][k]-idx[r['id'],b,parsing]['metrics'][k] for r in rows if k in r['metrics'] and k in idx[r['id'],b,parsing]['metrics']]
                    if vals:z[k]={'n':len(vals),'difference':statistics.mean(vals),'ci95':bootstrap(vals)}
                out[f'{a} minus {b}|{d}|{parsing}']=z
    (OUT/'contrasts.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
