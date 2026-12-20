"""Paired audio-control effects within the prespecified interval-CV strata."""
import json, statistics
from data import *
from score import bootstrap

def main():
    selection=json.loads((OUT/'prefix_control_selection.json').read_text())
    rows=read(OUT/'recording_scores.jsonl')
    idx={(r['recording_id'],r['condition']):r for r in rows if r['duration_s']==30 and r['parsing']=='canonical'}
    ordered=sorted(selection['recordings'],key=lambda k:(selection['cv'][k],k))
    out={}
    for label,ids in [('low_cv',ordered[:6]),('high_cv',ordered[-6:])]:
        out[label]={'recordings':ids,'effects':{}}
        for prefix in ('replay','self','format','oracle'):
            for control in ('zero','donor'):
                for scope in ('suffix','full'):
                    a=f'prefix_{prefix}_{control}_{scope}'
                    b=f'prefix_{prefix}_actual_{scope}'
                    stats={}
                    for metric in ('beat_f50','downbeat_f50'):
                        values=[idx[k,a]['metrics'][metric]-idx[k,b]['metrics'][metric] for k in ids if (k,a) in idx and (k,b) in idx]
                        if values:stats[metric]={'n':len(values),'difference':statistics.mean(values),'ci95':bootstrap(values)}
                    if stats:out[label]['effects'][a]=stats
    (OUT/'tempo_controls.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
