"""Score persisted generations and paired recording contrasts."""
import sys,json,re,collections,statistics,hashlib,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('research/overnight-rhythm-evidence').resolve()))
from timing import parse,score,match,paired,lines,dump,EPS
from continuous import parse_cont
D=Path('experiments/context_length_causal_audit')
OLD=Path('experiments/joint_tracking_mode_recovery')
def read(p):return [json.loads(s) for s in p.read_text().splitlines()]
def avg(v):
 v=[x for x in v if x is not None]
 return statistics.mean(v) if v else None
G={r['id']:[(t,'DB' if db else 'B') for t,db in r['events']] for r in read(OLD/'references.jsonl')}
DON=json.loads((D/'donors.json').read_text())['blocks']
def subset(rid,j,local=False):
 return [(t-5*j if local else t,k) for t,k in G[rid] if 5*j-EPS<=t<5*j+5-EPS]
def token_stats(row,tok):
 if 'logp' not in row:return {}
 ids=row['reference_ids'][:-1];lp=row['logp'];text=tok.decode(ids,skip_special_tokens=False)
 enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
 kinds=['unknown']*len(ids);event=[]
 if enc['input_ids']==ids:
  spans=[]
  for m in re.finditer(r'\d+(?:\.\d+)?',text):spans.append((m.start(),m.end(),'timestamp'))
  for m in re.finditer(r'\b(?:DB|B)\b',text):spans.append((m.start(),m.end(),'type'))
  kinds=[]
  for a,b in enc['offset_mapping']:
   ks={k for l,h,k in spans if a<h and b>l}
   kinds.append(next(iter(ks)) if len(ks)==1 else 'mixed' if ks else 'format')
  start=0
  for line in text.splitlines(keepends=True):
   end=start+len(line)
   ix=[i for i,(a,b) in enumerate(enc['offset_mapping']) if a<end and b>start]
   if ix:event.append(dict(tokens=len(ix),logp=sum(lp[i] for i in ix)))
   start=end
 kinds=kinds+['eos']
 by={}
 for k in sorted(set(kinds)):
  v=[p for p,c in zip(lp,kinds) if c==k];by[k]=dict(n=len(v),mean=avg(v),sum=sum(v))
 return dict(first=lp[0],mean=avg(lp[:-1]),kinds=by,events=event)
def classify(ev,g,task,lo,hi):
 kinds=('beat','downbeat') if task=='joint_list' else ('beat',) if task=='beat_list' else ('downbeat',)
 result={};errs={}
 for kind in kinds:
  pp=[t for t,k in ev if kind=='beat' or k=='DB'];gg=[t for t,k in g if kind=='beat' or k=='DB']
  ps=match(gg,pp,.05);gi={i for i,j in ps};pj={j for i,j in ps}
  bins=[dict(total=0,missing=0) for _ in range(4)]
  for i,t in enumerate(gg):
   q=min(3,max(0,int(4*(t-lo)/max(hi-lo,1e-6))));bins[q]['total']+=1;bins[q]['missing']+=i not in gi
  result[kind]=dict(missing=len(gg)-len(gi),inserted=len(pp)-len(pj),by_position=bins)
  if task=='joint_list' and kind=='beat':
   typed=match([t for t,k in g],[t for t,k in ev],.05)
   errs['wrong_type']=sum(g[i][1]!=ev[j][1] for i,j in typed)
 return dict(**result,**errs)
def score_row(row,family,tok):
 cond=row.get('condition','');rid=row.get('id');j=row.get('block',0);task=row.get('task','joint_list')
 lo=5*j;hi=lo+5;local=cond.startswith('D') or cond.startswith('A') or family=='broad'
 cut=row.get('cut',0)
 if family=='broad':
  g=[tuple(x) for x in row['reference']];lo=0;hi=5;local=True
 elif family=='history' or family=='factorial':
  local=False;lo=cut or 2.5;hi=5;g=[(t,k) for t,k in subset(rid,0) if t>=lo]
 else:
  if family=='duration':j=0;lo=0;hi=5
  g=subset(rid,j,local)
  if local:lo=0;hi=5
 if family=='history' and row['condition']=='C0':pass
 gen=row['generation'];txt=gen['text']
 dur=30 if not local else 5
 ev,valid=parse_cont(txt,dur,task,gen['eos'])
 out=[(t,k) for t,k in ev if not lo-EPS<=t<hi-EPS and not (family=='history' and cond=='C0' and t<lo)]
 inrange=[(t,k) for t,k in ev if lo-EPS<=t<hi-EPS]
 # Retain continuous scoring at original coordinates. Parser reproduces historical 20ms extraction.
 gold=[(t,k=='DB') for t,k in g];sc=score(inrange,gold)
 # Frame scoring collapses coincident frame events; downbeat wins a tie.
 pf={};gf={}
 for t,k in inrange:
  f=math.floor(t*50+.5)/50;pf[f]=pf.get(f,False) or k=='DB'
 for t,k in gold:
  f=math.floor(t*50+.5)/50;gf[f]=gf.get(f,False) or k
 frame_sc=score([(t,'DB' if k else 'B') for t,k in sorted(pf.items())],sorted(gf.items()))
 for metric,v in sc.items():
  kind='downbeat' if metric.startswith('downbeat') else 'beat'
  v['n_ref']=sum(kind=='beat' or k=='DB' for t,k in g)
  v['n_pred']=sum(kind=='beat' or k=='DB' for t,k in inrange)
 if task=='beat_list':sc={k:v for k,v in sc.items() if k.startswith('beat')}
 if task=='downbeat_list':
  # score() expects DB for both reference and prediction.
  sc={k:v for k,v in sc.items() if k.startswith('downbeat')}
 donor_matches=0;donor_n=0
 if cond=='B3':
  dg=[]
  for block in range((row.get('duration') or 30)//5 if family=='duration' else 6):
   if block==j:continue
   d=DON[rid+'|'+str(block)]
   if d:
    dg.extend((t-5*d['block']+5*block,k) for t,k in subset(d['id'],d['block']))
  dg.sort();dp=match([t for t,k in dg],[t for t,k in out],.05);donor_matches=len(dp);donor_n=len(out)
 return dict(family=family,id=rid or row.get('recording_id'),condition=cond,task=task,block=j,
  offset=row.get('offset_seconds'),duration=row.get('duration'),cut=row.get('cut'),
  audio=row.get('audio'),adapter=row.get('adapter'),scope=row.get('scope'),history=row.get('history'),
  valid=valid,target_valid=bool(valid and not out),eos=gen['eos'],out_of_range=len(out),donor_out_matches=donor_matches,donor_out_n=donor_n,
  metrics=sc,frame_f={k:v['f'] for k,v in frame_sc.items()},strict={k:v['f'] if valid else 0 for k,v in sc.items()},
  errors=classify(inrange,g,task,lo,hi),token=token_stats(row,tok),
  input_tokens=row.get('input_tokens'),output_tokens=len(gen['ids']),wall_s=row.get('wall_s'),
  peak_bytes=row.get('peak_allocated_bytes'))
def key(r):
 return (r['family'],r['condition'],r['task'],r['block'],r['offset'],r['duration'],r['cut'],r['audio'],r['adapter'],r['scope'],r['history'])
def fmtkey(k):return '|'.join('' if x is None else str(x) for x in k)
def group_summary(rs):
 metrics={}
 for k in rs[0]['metrics']:
  metrics[k]={m:avg([r['metrics'][k][m] for r in rs]) for m in rs[0]['metrics'][k]}
  metrics[k]['strict_f']=avg([r['strict'][k] for r in rs])
  n=sum(r['metrics'][k]['matches'] for r in rs);nr=sum(r['metrics'][k]['n_ref'] for r in rs);npred=sum(r['metrics'][k]['n_pred'] for r in rs)
  metrics[k]['pooled']=dict(matches=n,reference=nr,predicted=npred,f=2*n/(nr+npred) if nr+npred else 1.,precision=n/npred if npred else float(not nr),recall=n/nr if nr else float(not npred),mae_ms=sum((r['metrics'][k]['mae_ms'] or 0)*r['metrics'][k]['matches'] for r in rs)/n if n else None)
 token={}
 for kind in ('timestamp','type','format','mixed','eos'):
  vals=[r['token'].get('kinds',{}).get(kind,{}).get('mean') for r in rs]
  token[kind]=avg(vals)
 return dict(frame_f={k:avg([r['frame_f'][k] for r in rs]) for k in rs[0]['metrics']},n=len(rs),valid=avg([r['valid'] for r in rs]),target_valid=avg([r['target_valid'] for r in rs]),eos=avg([r['eos'] for r in rs]),
  out_of_range=sum(r['out_of_range'] for r in rs),donor_out_matches=sum(r['donor_out_matches'] for r in rs),
  donor_out_n=sum(r['donor_out_n'] for r in rs),metrics=metrics,
  first_logp=avg([r['token'].get('first') for r in rs]),mean_logp=avg([r['token'].get('mean') for r in rs]),
  token_kind_mean_logp=token,input_tokens=avg([r['input_tokens'] for r in rs]),output_tokens=avg([r['output_tokens'] for r in rs]),
  wall_s=avg([r['wall_s'] for r in rs]),peak_bytes=max((r['peak_bytes'] or 0) for r in rs),
  errors={k:sum(r['errors'].get('wrong_type',0) for r in rs) for k in ['wrong_type']},
  position={kind:[dict(total=sum(r['errors'].get(kind,{}).get('by_position',[{}]*4)[i].get('total',0) for r in rs),
    missing=sum(r['errors'].get(kind,{}).get('by_position',[{}]*4)[i].get('missing',0) for r in rs)) for i in range(4)]
    for kind in ('beat','downbeat')})
def contrast(a,b):
 ids=sorted(set(a)&set(b))
 if not ids:return None
 out={'n':len(ids)}
 for metric in ('beat20','beat50','beat70','downbeat20','downbeat50','downbeat70'):
  if metric in a[ids[0]]['metrics'] and metric in b[ids[0]]['metrics']:
   out[metric]=paired([a[i]['metrics'][metric]['f']-b[i]['metrics'][metric]['f'] for i in ids])
 for m in ('first','mean'):
  if all(m in a[i]['token'] and m in b[i]['token'] for i in ids):
   out['logp_'+m]=paired([a[i]['token'][m]-b[i]['token'][m] for i in ids])
 return out
def main():
 from transformers import AutoTokenizer
 from common import QWEN
 tok=AutoTokenizer.from_pretrained(QWEN,local_files_only=True)
 allrows=[]
 for family in ('primary','standalone','extended','position','duration','history','factorial','broad','surround','scope'):
  p=D/(family+'_raw.jsonl')
  if not p.exists():continue
  raw=read(p);assert len(raw)==len({r['key'] for r in raw})
  extra_path=D/'position_extra_raw.jsonl'
  extra={(r['id'],r['offset_seconds'],r['condition']):r for r in read(extra_path)} if family=='position' and extra_path.exists() else {}
  for r in raw:
   output_family=family
   if family=='position' and 'generation' not in r:
    k=(r['id'],r['offset_seconds'],r['condition'])
    if k not in extra:continue
    r=dict(r,generation=extra[k]['generation'])
   if family=='duration':r['block']=0
   if family=='factorial':r['cut']=2.5;r['condition']='_'.join((r['adapter'],r['scope'],r['history']))
   if family=='broad':r['id']=r['recording_id']
   allrows.append(score_row(r,output_family,tok))
 # Natural C0 suffix from the unforced B4 generation.
 pp=D/'primary_raw.jsonl'
 if pp.exists() and (D/'history_raw.jsonl').exists():
  for r in read(pp):
   if r['condition']!='B4':continue
   for cut in (1.,2.5,4.):
    z={k:v for k,v in r.items() if k not in ('reference_ids','logp','token_kinds')};z.update(condition='C0',cut=cut,audio='actual')
    allrows.append(score_row(z,'history',tok))
 lines(D/'scored.jsonl',allrows)
 groups=collections.defaultdict(dict)
 for r in allrows:
  k=key(r);assert r['id'] not in groups[k],(k,r['id']);groups[k][r['id']]=r
 summaries={fmtkey(k):group_summary(list(v.values())) for k,v in groups.items()}
 dump(D/'summary.json',summaries)
 contrasts={}
 pairs=[('B4','B3'),('B4','B6'),('B3','B6'),('B6','D0'),('D1','D0'),('D2','D0'),('D3','D1'),('D4','D0'),('D4c','D0'),('D3','D2'),('D1','D3'),('S2','S3'),('S1','D0'),('B4','B0'),('B4','B1'),('B4','B2'),('B4','B5'),('B0','B6'),
        ('A1','A0'),('A2','A0'),('A3','A2'),('A4','A0'),('C1','C0'),('C2','C1'),
        ('C3','C2'),('C4','C2'),('C5','C2'),('C6','C2'),('C7','C2'),('C8','C1')]
 for k,a in groups.items():
  fam,c,task,block,offset,dur,cut,audio,ad,scope,hist=k
  for left,right in pairs:
   if c!=left:continue
   kk=(fam,right,task,block,offset,dur,cut,audio,ad,scope,hist)
   if kk not in groups and right=='A0' and fam=='position':
    kk=(fam,right,task,block,10,dur,cut,audio,ad,scope,hist)
   if kk not in groups and fam=='scope' and right=='D0':
    kk=('primary',right,task,block,offset,dur,cut,audio,ad,scope,hist)
   if kk not in groups and fam=='surround':
    kk=('extended',right,task,block,offset,dur,cut,audio,ad,scope,hist)
    if kk not in groups and block==0:kk=('primary',right,task,block,offset,dur,cut,audio,ad,scope,hist)
   if kk not in groups and fam=='extended' and block==0 and right in ('B6','B4','B3','D0','D1'):
    kk=('primary',right,task,block,offset,dur,cut,audio,ad,scope,hist)
   if kk in groups:
    z=contrast(a,groups[kk])
    if z:contrasts[fmtkey(k)+' minus '+right]=z
 dump(D/'contrasts.json',contrasts)
 print('scored',len(allrows),'groups',len(groups),'contrasts',len(contrasts))
if __name__=='__main__':main()
