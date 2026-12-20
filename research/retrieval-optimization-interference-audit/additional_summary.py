"""Paired structured contrasts, functional generation and tracking error summaries."""
import collections,statistics
from common import OUT
from bundles import read
from summarize import answer_score,ci
from analyze import dump
def pair(rows,base,metric):
    b={r['index']:r for r in base};d=collections.defaultdict(list)
    for r in rows:
        if r['index'] in b and metric in r['metrics'] and metric in b[r['index']]['metrics']:
            d[r['recording_id']].append(r['metrics'][metric]-b[r['index']]['metrics'][metric])
    v=[statistics.mean(x) for x in d.values()]
    return {'recordings':len(v),'difference':statistics.mean(v) if v else None,'ci95':ci(v)}
def main():
    manifest=read(OUT/'full_manifest.jsonl');rel={}
    for path in (OUT/'full_predictions').glob('*.jsonl'):
        rows=[]
        for p in read(path):
            e=manifest[p['index']]
            if e['panel']!='relational':continue
            r=e['row'];m,_=answer_score(r,p)
            rows.append({'index':p['index'],'recording_id':r['recording_id'],'metrics':m})
        rel[path.stem]=rows
    contrasts={}
    for name,rows in rel.items():
        if '_structured_' not in name:continue
        direct=name.split('_structured_')[0]+'_direct'
        contrasts[name+' minus '+direct]=pair(rows,rel[direct],'accuracy')
    fp=read(OUT/'functional_generation.jsonl');groups=collections.defaultdict(list)
    for r in fp:groups[(r['label'],r['readout'],r['mode'],r['task'],r['direction'])].append(r)
    functional={}
    for (label,readout,mode,task,direction),rs in groups.items():
        if task=='none':continue
        baseline=groups[(label,readout,mode,'none','none')]
        out={}
        for k in rs[0]['metrics']:
            a={r['recording_id']:r['metrics'][k] for r in rs}
            b={r['recording_id']:r['metrics'][k] for r in baseline}
            v=[a[i]-b[i] for i in sorted(a.keys()&b.keys())]
            out[k]={'difference':statistics.mean(v),'ci95':ci(v),'recordings':len(v)}
        functional['|'.join((label,readout,mode,task,direction))]=out
    errors=collections.defaultdict(list)
    for r in read(OUT/'tracking_error_rows.jsonl'):errors[(r['label'],str(r['duration_s']))].append(r)
    tracking={}
    for k,rs in errors.items():
        bins={}
        for b in range(4):
            counter=collections.Counter()
            for r in rs:counter.update(r['bins'].get(str(b),{}))
            bins[str(b)]=dict(counter)
        tracking['|'.join(k)]={'n':len(rs),'totals':{m:sum(r[m] for r in rs) for m in ('missing','inserted','wrong_type','duplicates','near_timing_drift','premature','truncated')},'position_quartiles':bins}
    dump(OUT/'additional_summary.json',{'structured_vs_direct':contrasts,'functional_generation_paired':functional,'tracking_errors':tracking})
if __name__=='__main__':main()
