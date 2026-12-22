"""Compare fresh local generations to historical rows without selecting on outcomes."""
from timing import *
def main():
    a={(r['id'],r['window']):r for r in read(OUT/'local_fresh.jsonl')}
    b={(r['id'],r['window']):r for r in read(OLD/'segments_local.jsonl') if not r['id'].startswith('5|')}
    assert set(a)==set(b)
    out={}
    for d in (10,20,30):
      ids=[k for k in a if k[0].startswith(str(d)+'|')]
      out[str(d)]=dict(windows=len(ids),tokens_equal=sum(a[k].get('token_ids')==b[k].get('token_ids') for k in ids),
        raw_tokens_equal=sum(a[k].get('raw_token_ids')==b[k].get('raw_token_ids') for k in ids),
        text_equal=sum(a[k]['text']==b[k]['text'] for k in ids),eos_equal=sum(a[k]['eos']==b[k]['eos'] for k in ids),
        owned_events_equal=sum(a[k]['events']==b[k]['events'] for k in ids))
    dump(OUT/'local_replay_comparison.json',out)
if __name__=='__main__':main()
