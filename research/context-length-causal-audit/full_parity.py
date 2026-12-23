"""Compare fresh original-path controls to historical original predictions."""
from analyze import *
def main():
 old={r['id']:r for r in read(OLD/'original_0.jsonl')}
 rows=[r for r in read(D/'full_history_raw.jsonl') if r['condition']=='C0']
 out=[]
 for r in rows:
  p=old[r['id']];g=r['generation']
  out.append(dict(id=r['id'],same_text=g['text']==p['text'],same_tokens=g['ids']==p['raw_token_ids'],
    fresh_eos=g['eos'],historical_eos=p['eos'],fresh_tokens=len(g['ids']),historical_tokens=p['generated_tokens']))
 dump(D/'full_parity.json',out)
if __name__=='__main__':main()
