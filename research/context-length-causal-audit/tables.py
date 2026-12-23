"""Render compact tables and intervention coverage from the scored evidence."""
from analyze import *
def pct(v):return '--' if v is None else f'{100*v:.2f}'
def num(v):return '--' if v is None else f'{v:.3f}'
def main():
 s=json.loads((D/'summary.json').read_text());c=json.loads((D/'contrasts.json').read_text())
 out=['# Context audit tables','','F scores are recording macro percentages. Log probabilities are nats per token, excluding EOS in the mean.','',
 '| Condition | Task | Block | Offset | Cut | Audio | N | Beat F20 / F50 / F70 | Downbeat F20 / F50 / F70 | Valid / EOS | Mean logp |',
 '|---|---|---:|---:|---:|---|---:|---|---|---|---:|']
 for k,v in s.items():
  f,cond,task,block,offset,dur,cut,audio,ad,scope,hist=k.split('|')
  name=f+' '+cond+(f' {dur}s' if dur else '')+(f' {ad}/{scope}/{hist}' if ad else '')
  def vals(kind):
   return ' / '.join(pct(v['metrics'].get(kind+str(t),{}).get('f')) for t in (20,50,70))
  out.append(f'| {name} | {task} | {block} | {offset or "--"} | {cut or "--"} | {audio or "--"} | {v["n"]} | {vals("beat")} | {vals("downbeat")} | {pct(v["valid"])} / {pct(v["eos"])} | {num(v["mean_logp"])} |')
 out+=['','## Paired contrasts','','Differences are percentage points with 95% recording bootstrap intervals. Log probability differences are in nats.','',
 '| Contrast | N | Beat F50 | Downbeat F50 | Mean logp |','|---|---:|---:|---:|---:|']
 for k,v in c.items():
  def ci(m,scale):
   if m not in v:return '--'
   z=v[m];return f'{scale*z["difference"]:+.3f} [{scale*z["ci95"][0]:+.3f}, {scale*z["ci95"][1]:+.3f}]'
  out.append(f'| {k} | {v["n"]} | {ci("beat50",100)} | {ci("downbeat50",100)} | {ci("logp_mean",1)} |')
 (D/'TABLES.md').write_text('\n'.join(out)+'\n')
 h={}
 for fam in ('history','full_history'):
  p=D/(fam+'_raw.jsonl')
  if not p.exists():continue
  groups=collections.defaultdict(list)
  for r in read(p):
   if r['condition']=='C0':continue
   groups[r['condition'],str(r.get('audio','actual'))].append(r)
  h[fam]={}
  for (cond,audio),rs in groups.items():
   replay=[r['replay'] for r in rs if r.get('replay') and r['replay']['n']>0]
   h[fam][cond+'|'+audio]=dict(n=len(rs),changed=sum(bool(r.get('changed')) for r in rs),
    nonempty_prefix=sum(bool(r.get('prefix_ids')) for r in rs),replay_n=len(replay),
    replay_equal=sum(r['equal'] for r in replay))
 dump(D/'history_contracts.json',h)
 eq={}
 for k,v in c.items():
  eq[k]={}
  for m,z in v.items():
   if m=='n':continue
   margin=.02 if m.startswith('logp') else .01
   eq[k][m]=dict(margin=margin,ci95=z['ci95'],within_margin=z['ci95'][0]>=-margin and z['ci95'][1]<=margin)
 dump(D/'equivalence.json',eq)
if __name__=='__main__':main()
