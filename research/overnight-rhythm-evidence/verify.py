"""Verify saved coverage, split restrictions, paired scoring and pinned sources."""
import sys,json,collections,statistics,argparse,subprocess
from pathlib import Path
from timing import *
from provenance import sha
def main(sources):
    man=read(OLD/'manifest.jsonl');protocol=json.loads((OUT/'protocol.json').read_text())
    assert len(man)==len({r['id'] for r in man})==236
    assert {r['id'] for r in man}=={r['id'] for r in protocol['panel']}
    assert collections.Counter(r['duration_s'] for r in man)=={5:59,10:59,20:59,30:59}
    assert all(z['split']=='development' and z['corpus'].lower()!='gtzan' for r in man for z in r['rows'].values())
    pm=json.loads((OUT/'probe_manifest.json').read_text())
    assert len(pm['train'])==len(pm['dev'])==24
    assert not {r['id'] for r in pm['train']}&{r['id'] for r in pm['dev']}
    expected={'native_controls.jsonl':59,'c001_peaks.jsonl':59,'dense_et.jsonl':59,'dense_c001.jsonl':59,
      'context_baselines.jsonl':118,'context_extra.jsonl':118,'windows_B.jsonl':472,'windows_C_30_all.jsonl':472,
      'windows_B_10_all.jsonl':177,'windows_B_20_all.jsonl':295,'standalone_full.jsonl':118,
      'standalone_B.jsonl':944,'local_fresh.jsonl':944,'local_dense.jsonl':59,'local_dense_v2.jsonl':59,'qa_atomic_raw.jsonl':72,'qa_streams_raw.jsonl':72,'range_raw.jsonl':118}
    for file,n in expected.items():assert len(read(OUT/file))==n,(file,n)
    for file,key in [('context_baselines.jsonl',('id',)),('context_extra.jsonl',('id',)),
       ('windows_B.jsonl',('id','window')),('windows_C_30_all.jsonl',('id','window')),
       ('local_fresh.jsonl',('id','window')),('standalone_full.jsonl',('id','task','window')),
       ('standalone_B.jsonl',('id','task','window')),('qa_atomic_raw.jsonl',('id','task')),
       ('qa_raw.jsonl',('id','condition','task'))]:
        rs=read(OUT/file);assert len({tuple(r[k] for k in key) for r in rs})==len(rs),file
    rs=read(OUT/'tracking_recordings.jsonl');summary=json.loads((OUT/'tracking_summary.json').read_text())
    groups=collections.defaultdict(list)
    for r in rs:groups[str(r['duration_s'])+'|'+r['method']].append(r)
    for key,group in groups.items():
        assert summary[key]['n']==len(group)
        for metric in ('beat20','downbeat20','beat50','downbeat50','beat70','downbeat70'):
            v=statistics.mean(r['continuous'][metric]['f'] for r in group)
            assert abs(v-summary[key]['metrics'][metric]['f'])<1e-12,(key,metric)
    assert all(len(v)==59 for k,v in groups.items() if not k.startswith('5|'))
    assert all(r['tokens_equal'] and r['text_equal'] and r['eos_equal'] for r in json.loads((OUT/'parity.json').read_text()))
    for path,h in protocol['inputs'].items():assert sha(path)==h,path
    checked={}
    if sources:
      from common import O2,EXPECTED,REV,QWEN
      from c001 import CK,EXPECTED as CEXP
      from segments import CKPT
      for name,path,expected_sha in [('O2',O2,EXPECTED),('ExploreThis',CKPT,'fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'),('C001',CK,CEXP)]:
        actual=sha(path);assert actual==expected_sha;checked[name]=actual
      for split in ('train','dev'):
        for r in pm[split]:
          assert sha(r['feature_cache'])==r['feature_sha256'] and sha(r['annotation'])==r['annotation_sha256']
      prov=json.loads((OUT/'provenance.json').read_text())
      for path,h in prov['runtime_source_sha256'].items():assert sha(path)==h,path
      for path,h in prov['qwen_snapshot_files'].items():assert sha(Path(QWEN)/path)==h,path
      assert REV==prov['qwen_revision']
    dump(OUT/'verification.json',dict(status='passed',panel_rows=len(man),coverage=expected,
      tracking_groups=len(groups),source_hashes=checked,probe_split_disjoint=True,
      note='No explicit work identifiers in the manifest; bootstrap clusters by recording.'))
    print('Verification passed',len(man),'panel rows',len(groups),'tracking groups')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sources',action='store_true');main(p.parse_args().sources)
