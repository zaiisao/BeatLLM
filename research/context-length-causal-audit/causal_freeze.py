"""Freeze outcome-blind panel, donor rules and contrasts before inference."""
import collections, hashlib, json, pathlib, subprocess
P=pathlib.Path
D=P('experiments/context_length_causal_audit')
OLD=P('experiments/joint_tracking_mode_recovery')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def read(p):return [json.loads(x) for x in p.read_text().splitlines()]
def write(p,x):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def main():
 D.mkdir(parents=True,exist_ok=True)
 rows=read(OLD/'manifest.jsonl')
 assert len(rows)==236 and all(r['rows']['joint_list']['split']=='development' and r['rows']['joint_list']['corpus']!='gtzan' for r in rows)
 long=[r for r in rows if r['duration_s']==30]
 assert len(long)==59
 groups=collections.defaultdict(list)
 for r in long:groups[r['rows']['joint_list']['corpus']].append(r)
 rank=lambda r:hashlib.sha256(('context-causal-v1|'+r['id']).encode()).hexdigest()
 smoke=[]
 for k,v in sorted(groups.items()):
  smoke.extend(sorted(v,key=rank)[:6 if k=='asap' else 2])
 panel=[dict(id=r['id'],recording_id=r['recording_id'],corpus=r['rows']['joint_list']['corpus'],
             start_frame=r['rows']['joint_list']['start_frame'],cache=r['rows']['joint_list']['feature_cache'],
             cache_sha256=r['rows']['joint_list']['feature_cache_sha256']) for r in sorted(long,key=lambda r:r['id'])]
 for r in panel:assert sha(r['cache'])==r['cache_sha256']
 protocol=dict(version=1,base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
  manifest_sha256=sha(OLD/'manifest.jsonl'),references_sha256=sha(OLD/'references.jsonl'),
  prior_report_sha256=sha('experiments/overnight_rhythm_evidence/REPORT.md'),
  panel=panel,smoke=[r['id'] for r in smoke],duration_panel='59 matched recordings x 5/10/20/30 seconds; original references',
  target_windows='six nonoverlapping 5s blocks; early/middle/late blocks 0,2,5',
  primary=['B4-B3 correct vs unrelated visible music, identical target and exact slot count',
           'B4-B6 visible vs target only','D0-D1 local vs global adapter, same target and question',
           'A1-A0 uniform rotary offset, A2/A3 masked padding, A4 relative gap',
           'C2-C1 oracle vs own history, C3/C4/C5/C6/C7/C8 vs C1'],
  scope='Development only. Full 59 opening for B and D; fixed stratified subset for other windows, A and C.',
  donor='For each nontarget block choose a different recording block with exactly equal auxiliary count and timestamp token count; minimize standardized mean feature norm difference, then hash tie. No labels or scores. Report missing matches.',
  coordinates='All B conditions use global crop relative timestamp anchors for every block. Target-only B6 shares these anchors and explicit interval question. Reanchor donor block to destination grid. D uses local coordinates for all target windows.',
  metrics='continuous one-to-one maximum cardinality/minimum distance, 20/50/70ms; paired recording bootstrap 20000 seed 20261223; strict and recoverable separately',
  margins='No equivalence claim without paired 95% interval within +/-1 pp F50 or +/-0.02 nats per event token.',
  budget='Greedy 512 target tokens, 1200 full path, match budgets within contrasts. Prefix cuts fixed 1, 2.5, 4 seconds independent of annotations.',
  exclusions='No sealed data, no training. Donor matching failures and unsupported masking reported.',
  group_counts={k:len(v) for k,v in groups.items()})
 write(D/'protocol.json',protocol)
 print('frozen',len(panel),'smoke',len(smoke))
if __name__=='__main__':main()
