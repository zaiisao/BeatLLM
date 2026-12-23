"""Summarize matched conditional log probabilities without pooling token lengths."""
import collections, json, statistics
from score import D, read, ci
from train import ROOT

def main():
    output={}
    for path in sorted((ROOT/'logs').glob('diagnostic_*.jsonl')):
        model=path.stem.removeprefix('diagnostic_')
        rows=read(path); groups=collections.defaultdict(list)
        for r in rows:
            family=r.get('task','joint_event')
            groups[family,r['context'],r['history']].append(r)
        def clustered(vals):
            g=collections.defaultdict(list)
            for rid,v in vals:g[rid].append(v)
            return [statistics.mean(v) for v in g.values()]
        means={}
        for key,rs in groups.items():
            means['|'.join(key)]={}
            for field in ('total','mean'):
                v=clustered([(r['recording_id'],r[field]) for r in rs])
                means['|'.join(key)][field]=dict(n_recordings=len(v),mean=statistics.mean(v),ci95=ci(v))
        keyed={(r['index'],r['position'],r['context'],r['history']):r for r in rows}
        contrasts={}
        for label,left,right in [
            ('global_cut_minus_global_full',('global_cut','correct'),('global_full','correct')),
            ('local_cut_minus_global_cut',('local_cut','correct'),('global_cut','correct')),
            *[(c+'_shifted_minus_correct',(c,'shifted'),(c,'correct'))
              for c in ('global_full','global_cut','local_cut')],
            ('metrical_actual_minus_time_only',('actual','metrical_answer'),('time_only','metrical_answer'))]:
            pairs=[]
            for (i,pos,ctx,hist),r in keyed.items():
                if (ctx,hist)!=left:continue
                b=keyed.get((i,pos,*right))
                if b and r['target_ids']==b['target_ids']:
                    pairs.append((r['recording_id'],r['mean']-b['mean']))
            v=clustered(pairs)
            if v:contrasts[label]=dict(n_recordings=len(v),mean_token_logp_difference=statistics.mean(v),ci95=ci(v))
        output[model]=dict(n_rows=len(rows),means=means,paired_contrasts=contrasts)
    (D/'diagnostic_summary.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
