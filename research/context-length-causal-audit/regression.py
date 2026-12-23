"""Reuse the canonical five second frozen O2 predictions as a regression reference."""
from analyze import *
def main():
 manifest=read(Path('experiments/retrieval_optimization_interference_audit/full_manifest.jsonl'))
 preds={r['index']:r for r in read(Path('experiments/retrieval_optimization_interference_audit/full_predictions/O2_direct.jsonl'))}
 groups=collections.defaultdict(list);lookup={}
 for i,e in enumerate(manifest):
  if e['panel']!='canonical5_official_features':continue
  r=e['row'];assert r['split']=='development' and r['corpus'].lower()!='gtzan'
  if r['task'] not in ('beat_list','downbeat_list','joint_list'):continue
  p=preds[i];ev,v=parse(p['text'],5,r['task'],p['eos'])
  db=set(r['target_downbeat_frames']);g=[(x/50,x in db) for x in r['target_frames']]
  sc=score(ev,g);keys=('beat50','downbeat50') if r['task']=='joint_list' else ('beat50',) if r['task']=='beat_list' else ('downbeat50',)
  groups[r['task']].append({k:sc[k]['f'] for k in keys})
  lookup[i]=(r,p,sc)
 broad=read(D/'broad_raw.jsonl');diff=[]
 for x in broad:
  if x['condition']!='A0':continue
  i=int(x['key'].split('|')[0]);r,p,old=lookup[i]
  ev,v=parse(x['generation']['text'],5,'joint_list',x['generation']['eos'])
  db=set(r['target_downbeat_frames']);g=[(t/50,t in db) for t in r['target_frames']]
  new=score(ev,g)
  diff.append(dict(recording_id=r['recording_id'],same_text=x['generation']['text']==p['text'],
    **{k:new[k]['f']-old[k]['f'] for k in ('beat50','downbeat50')}))
 dump(D/'regression.json',dict(historical_tracking_rows=sum(map(len,groups.values())),
  canonical_questions=829,tracking_macro={k:{m:avg([x[m] for x in v]) for m in v[0]} for k,v in groups.items()},
  fresh_joint_subset_n=len(diff),same_text=sum(x['same_text'] for x in diff),
  fresh_minus_historical={k:paired([r[k] for r in diff]) for k in ('beat50','downbeat50')},
  note='Historical full panel retained as reference. Fresh five second replay is limited to the frozen broader subset; same frozen checkpoint.'))
if __name__=='__main__':main()
