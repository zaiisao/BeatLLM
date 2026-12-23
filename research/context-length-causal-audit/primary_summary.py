"""Score the completed primary panel independently of running later phases."""
from analyze import *
from common import QWEN
from transformers import AutoTokenizer
def main():
 tok=AutoTokenizer.from_pretrained(QWEN,local_files_only=True)
 rs=read(D/'primary_raw.jsonl')
 assert len(rs)==295
 g=collections.defaultdict(dict)
 for r in rs:
  s=score_row(r,'primary',tok);g[s['condition']][s['id']]=s
 out={c:group_summary(list(a.values())) for c,a in sorted(g.items())}
 out['contrasts']={a+'-'+b:contrast(g[a],g[b]) for a,b in [('B4','B3'),('B4','B6'),('B3','B6'),('B6','D0'),('D1','D0')]}
 dump(D/'primary_summary.json',out)
if __name__=='__main__':main()
