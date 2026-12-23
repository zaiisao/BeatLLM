"""Verify complete coverage, immutable input contracts and matched contrasts."""
from analyze import *
EXPECTED=dict(primary=295,standalone=590,extended=372,position=156,position_extra=96,
 history=360,factorial=96,duration=236,broad=92,surround=36,scope=36,full_history=100)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 p=json.loads((D/'protocol.json').read_text());panel={r['id']:r for r in p['panel']}
 assert len(panel)==59 and len(set(p['smoke']))==12
 assert sha(OLD/'manifest.jsonl')==p['manifest_sha256']
 assert sha(OLD/'references.jsonl')==p['references_sha256']
 man={r['id']:r for r in read(OLD/'manifest.jsonl')}
 assert all(man[i]['rows']['joint_list']['split']=='development' and man[i]['rows']['joint_list']['corpus'].lower()!='gtzan' for i in panel)
 counts={}
 for fam,n in EXPECTED.items():
  rows=read(D/(fam+'_raw.jsonl'));assert len(rows)==len({r['key'] for r in rows})==n,(fam,len(rows),n)
  if fam!='broad':assert all(r['id'] in panel for r in rows),fam
  else:assert len({r['recording_id'] for r in rows})==23
  assert len({r['config'] for r in rows})==1,fam
  for r in rows:
   if 'logp' in r:assert len(r['logp'])==len(r['reference_ids']) and all(math.isfinite(v) and v<=1e-3 for v in r['logp'])
   if 'generation' in r:assert isinstance(r['generation']['ids'],list)
  counts[fam]=n
 primary={(r['id'],r['condition']):r for r in read(D/'primary_raw.jsonl')}
 for rid in panel:
  rows=[primary[rid,c] for c in ('B3','B4','B6')]
  assert len({r['layout']['target_sha'] for r in rows})==1
  assert len({r['layout']['question_sha'] for r in rows})==1
  assert rows[0]['layout']['music_tokens']==rows[1]['layout']['music_tokens']
  assert rows[0]['input_tokens']==rows[1]['input_tokens']
  assert primary[rid,'D0']['layout']['question_sha']==primary[rid,'D1']['layout']['question_sha']
 scored=read(D/'scored.jsonl')
 for r in scored:
  for k,v in r['metrics'].items():assert 0<=v['f']<=1 and v['matches']<=min(v['n_ref'],v['n_pred'])
 prov=json.loads((D/'provenance.json').read_text())
 for path,h in prov['source_sha256'].items():assert sha(path)==h,path
 for path,k in [('o2','o2'),('explore_this','explore_this')]:assert sha(prov[k]['path'])==prov[k]['sha256']
 from timing import dump
 dump(D/'verification.json',dict(status='passed',counts=counts,scored_rows=len(scored),
   target_and_question_identity=True,matched_donor_token_counts=True,source_hashes_verified=True,
   note='Checkpoint hashes were rechecked. Qwen shard hashes are in provenance.json.'))
 print('Verified',counts,'scored rows',len(scored))
if __name__=='__main__':main()
