"""Controlled output history with identical suffix targets and continuous input."""
from run import *
def encode(tok,s):return tok(s,add_special_tokens=False)['input_ids'] if s else []
def completed(tok,ids,cut):
 # Retain only whole generated event lines strictly before the cut.
 best=0;events=[]
 for n in range(1,len(ids)+1):
  s=tok.decode(ids[:n],skip_special_tokens=True)
  if not s.endswith('\n'):continue
  lines=s.splitlines();ev=[]
  for line in lines:
   m=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*:\s*(B|DB)\s*',line)
   if not m:break
   ev.append((float(m[1]),m[2]))
  if len(ev)==len(lines) and all(0<=t<cut for t,k in ev):best=n;events=ev
  elif ev and any(t>=cut for t,k in ev):break
 return ids[:best],events
def corrupt(ev,cut,mode):
 v=list(ev);changed=False
 if mode=='C3' and v:
  i=len(v)-1;t,k=v[i];lo=v[i-1][0] if i else 0
  nt=t+.04 if t+.04<cut else t-.04
  if lo<=nt<cut:v[i]=(round(nt,2),k);changed=True
 if mode=='C4':
  ix=[i for i,(_,k) in enumerate(v) if k=='B']
  if ix:v.pop(ix[-1]);changed=True
 if mode=='C5' and v:
  t,k=v[-1];v[-1]=(t,'DB' if k=='B' else 'B');changed=True
 if mode=='C6':
  if len(v)>=2:
   a,b=v[-2][0],v[-1][0];t=round((a+b)/2,2)
   if a<t<b:v.insert(-1,(t,'B'));changed=True
 if mode=='C7':
  v=[(round(t,2),'DB' if i%4==0 else 'B') for i,t in enumerate(np_arange(.25,cut,.5))];changed=True
 return v,changed
def np_arange(a,b,c):
 import numpy as np
 return np.arange(a,b,c)
def main():
 model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);l=Layout(b,cfg)
 pri={r['key']:r for r in read(D/'primary_raw.jsonl')}
 path=D/'history_raw.jsonl'
 source=hashlib.sha256((config()+sha(D/'donors.json')+sha(Path(__file__))+sha(Path(__file__).with_name('run.py'))+sha(Path(__file__).with_name('core.py'))).encode()).hexdigest()
 old=read(path) if path.exists() else [];assert all(r['config']==source for r in old)
 done={r['key'] for r in old};assert len(done)==len(old)
 controls=set(sorted(SMOKE,key=lambda s:hashlib.sha256(('audio|'+s).encode()).hexdigest())[:6])
 with torch.inference_mode():
  for rid in SMOKE:
   actual=pri[f'{rid}|0|B4|joint_list']['generation']['ids']
   local=pri[f'{rid}|0|D0|joint_list']['generation']['ids']
   x,m,p,end,meta=binput(l,rid,0,'B4','joint_list')
   for cut in (1.,2.5,4.):
    own,oe=completed(b.tokenizer,actual,cut);loc,le=completed(b.tokenizer,local,cut)
    gold=target(rid,0);before=[(t,k) for t,k in gold if t<cut];suffix=[(t,k) for t,k in gold if t>=cut]
    for cond in ('C1','C2','C3','C4','C5','C6','C7','C8'):
     key=f'{rid}|{cut}|{cond}|actual'
     if key in done:continue
     changed=True
     if cond=='C1':ids=own;ev=oe
     elif cond=='C2':ev=before;ids=encode(b.tokenizer,reference_text(ev)) if ev else []
     elif cond=='C8':ids=loc;ev=le
     else:
      ev,changed=corrupt(before,cut,cond);ids=encode(b.tokenizer,reference_text(ev)) if ev else []
     result,_=measure(b,x,m,p,end,suffix,'joint_list',prefix=ids)
     replay=None
     if cond=='C1':
      gen=result['generation']['ids'];tail=actual[len(own):];n=min(32,len(gen),len(tail));replay=dict(n=n,equal=gen[:n]==tail[:n])
     append(path,dict(key=key,config=source,id=rid,cut=cut,condition=cond,audio='actual',
       prefix_ids=ids,prefix_events=ev,changed=changed,replay=replay,layout=meta,**result))
     done.add(key);print(key,flush=True)
    if rid in controls:
     for audio in ('zero','donor'):
      xx=x.clone()
      # Leave timestamp anchors intact; replace projected musical slots only.
      blocks,_=bblocks(l,rid,0,'B4');offset=0
      for j,(v,k) in enumerate(blocks):
       ix=torch.where(k==1)[0]+offset
       if audio=='zero':xx[:,ix]=0
       else:
        donor=DON[rid+'|'+str(j)]
        if donor is None:raise ValueError('no audio donor')
        dv,dk=l.block(proj(donor['id'])['local'][donor['block']],j)
        assert int((dk==1).sum())==len(ix)
        xx[:,ix]=dv[:,dk==1]
       offset+=v.shape[1]
      for cond,ids,ev in [('C1',own,oe),('C2',encode(b.tokenizer,reference_text(before)) if before else [],before)]:
       key=f'{rid}|{cut}|{cond}|{audio}'
       if key in done:continue
       result,_=measure(b,xx,m,p,end,suffix,'joint_list',prefix=ids)
       append(path,dict(key=key,config=source,id=rid,cut=cut,condition=cond,audio=audio,
        prefix_ids=ids,prefix_events=ev,changed=True,layout=meta,**result))
       done.add(key);print(key,flush=True)
if __name__=='__main__':main()
