"""Check complete, unique authorized outputs before publishing."""
import collections,json
from data import *
def main():
    rows=read(OUT/'manifest.jsonl');ids={r['id'] for r in rows}
    assert len(ids)==236 and len({r['recording_id'] for r in rows})==59
    assert all(r['rows']['joint_list']['split']=='development' and r['rows']['joint_list']['corpus'].lower()!='gtzan' for r in rows)
    counts={}
    for name,keys,n in [('guidance_0',('id',),236),('original_0',('id',),236),
      ('standalone_0',('id','task'),236),('historical_standalone',('id','task'),236),
      ('prefix',('id','condition','audio'),944),('prefix_controls',('id','condition','audio'),96),
      ('segments_full',('id','window'),944),('segments_local',('id','window'),944)]:
        if name.startswith('segments') and not (OUT/(name+'.jsonl')).exists():continue
        rs=read(OUT/(name+'.jsonl'));assert len(rs)==n,(name,len(rs),n)
        assert len({tuple(r[k] for k in keys) for r in rs})==n
        assert all(r['id'] in ids for r in rs)
        counts[name]=n
    assert sha(OUT/'manifest.jsonl')==json.loads((OUT/'freeze.json').read_text())['manifest_sha256']
    p=json.loads((OUT/'replay_parity.json').read_text())
    counts['exact_cached_replays']=sum(v['full_equal'] for k,v in p.items() if k.endswith('|actual'))
    (OUT/'verification.json').write_text(json.dumps({'passed':True,'counts':counts},indent=2)+'\n')
    print(counts)
if __name__=='__main__':main()
