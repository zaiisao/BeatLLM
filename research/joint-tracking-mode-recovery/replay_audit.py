"""Verify entire generated token suffixes against original captured tokens."""
import json,collections,statistics
from data import *
from score import bootstrap
def main():
    orig={r['id']:r for r in read(OUT/'original_0.jsonl')}
    out={}
    for file in ('prefix.jsonl','prefix_controls.jsonl'):
        if not (OUT/file).exists():continue
        groups=collections.defaultdict(list)
        for r in read(OUT/file):
            if r['condition']!='replay':continue
            ids=orig[r['id']]['token_ids'];prefix=r['prefix_ids'];suffix=r['suffix_ids']
            matched_prefix=ids[:len(prefix)]==prefix
            target=ids[len(prefix):]
            n=min(32,len(target),len(suffix))
            groups[r['id'].split('|',1)[0]+'|'+r['audio']].append({
              'id':r['id'],'prefix_matches':matched_prefix,'full_equal':matched_prefix and target==suffix and r['eos']==orig[r['id']]['eos'],
              'first32_equal':bool(n and target[:n]==suffix[:n]),'compared_tokens':min(len(target),len(suffix))})
        for k,rs in groups.items():
            out[k]={'n':len(rs),'prefix_matches':sum(r['prefix_matches'] for r in rs),
              'full_equal':sum(r['full_equal'] for r in rs),'first32_equal':sum(r['first32_equal'] for r in rs),'rows':rs}
    out['historical_comparison']={'n':len(orig),'exact_text_matches':sum(
        r['text']==next(e['original']['text'] for e in manifest if e['id']==k) for k,r in orig.items()
    )} if (manifest:=read(OUT/'manifest.jsonl')) else {}
    (OUT/'replay_parity.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
