"""Fixed-template free and single-token constrained answers for supported variables."""
import sys,json,os,time,statistics,collections
from pathlib import Path
sys.path.insert(0,str(Path('research/joint-tracking-mode-recovery').resolve()))
from infer import *
from probes import freeze,sha
from timing import OUT,dump,lines,paired,native_events,parse,OLD
PROMPTS={
 'meter':('What is the most frequent number of beats per complete bar in this excerpt? Return one digit 1 to 7, or 0 if no complete bar exists.',list('01234567')),
 'position':('At 5.00 seconds, which numbered beat of the bar is in progress? Count from 1 at the downbeat. Return one digit 1 to 7, or 0 if the position is unavailable.',list('01234567')),
 'change':('Compare median inter-beat intervals whose midpoints fall in the first versus second five seconds. Return 1 if the second half is faster by more than 5%, 2 if slower by more than 5%, 3 otherwise, or 0 if either half has fewer than two intervals.',list('0123'))}
def gold(ev):
    beats=sorted(t for t,k in ev);db=sorted(t for t,k in ev if k=='DB')
    bars=[(a,b,sum(a<=t<b for t in beats)) for a,b in zip(db,db[1:])]
    counts=[n for a,b,n in bars if 1<=n<=7]
    meter=collections.Counter(counts).most_common(1)[0][0] if counts else 0
    pos=0
    for a,b,n in bars:
        if a<=5<b and 1<=n<=7:pos=sum(a<=t<=5 for t in beats);break
    d=[[],[]]
    for a,b in zip(beats,beats[1:]):d[int((a+b)/2>=5)].append(b-a)
    change=0
    if min(map(len,d))>=2:
        ratio=statistics.median(d[1])/statistics.median(d[0])
        change=1 if ratio<.95 else 2 if ratio>1.05 else 3
    return dict(meter=str(meter),position=str(pos),change=str(change))
def human(r):
    ev=[]
    for l in Path(r['annotation']).read_text().splitlines():
        p=l.split()
        if len(p)>=2:
            t=float(p[0])-r['start_frame']/50
            if 0<=t<10:ev.append((t,'DB' if int(float(p[1]))==1 else 'B'))
    return ev
def run():
    man=freeze()['dev'];path=OUT/'qa_atomic_raw.jsonl'
    old=read(path) if path.exists() else []
    config=__import__('hashlib').sha256((sha(OUT/'probe_manifest.json')+json.dumps(PROMPTS,sort_keys=True)).encode()).hexdigest()
    assert all(r.get('config')==config for r in old)
    done={(r['id'],r['task']) for r in old};assert len(done)==len(old)
    dump(OUT/'qa_atomic_config.json',dict(prompts=PROMPTS,manifest_sha256=sha(OUT/'probe_manifest.json'),
       note='Fixed midpoint and units, no answer-dependent prompts. Likelihood is the next-token distribution over the listed single-token digits.'))
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False)
    with torch.inference_mode(),path.open('a') as out:
      for r in man:
       if all((r['id'],t) in done for t in PROMPTS):continue
       f=load_feature_cache(r['feature_cache'],device='cuda:0')
       fl,ft,al,at=model.adapter_inputs(f)
       m=interleave_explicit_anchors(fl,ft,al,at,b.tokenizer,b.embedding_layer,cfg)
       for task,(q,choices) in PROMPTS.items():
        if (r['id'],task) in done:continue
        ids=[b.tokenizer.encode(c,add_special_tokens=False) for c in choices]
        assert all(len(v)==1 for v in ids),(choices,ids)
        qi=b.chat_ids([dict(role='user',content=q)],enable_thinking=False,add_generation_prompt=True)
        inp=compose_question_embeddings(m,qi,b.embedding_layer)
        clear_rotary_state(b)
        hidden=b.model.model(inputs_embeds=inp,attention_mask=torch.ones(inp.shape[:2],device=inp.device,dtype=torch.long),use_cache=False,return_dict=True).last_hidden_state[:,-1]
        logits=b.model.lm_head(hidden).float()[0]
        scores=torch.log_softmax(logits,dim=-1)[[v[0] for v in ids]].cpu().tolist()
        pred=batch(b,[inp],32)[0]
        out.write(json.dumps(dict(id=r['id'],task=task,config=config,choices=choices,log_likelihood=scores,**pred))+'\n')
        out.flush();os.fsync(out.fileno())
       print(r['id'],flush=True)
def score_all():
    man={r['id']:r for r in freeze()['dev']};raw=read(OUT/'qa_atomic_raw.jsonl')
    assert len({(r['id'],r['task']) for r in raw})==len(raw)
    old={(r['recording_id'],r['duration_s']):r for r in read(OLD/'manifest.jsonl')}
    preds={r['id']:r for r in read(OUT/'context_baselines.jsonl')}
    joint={r['id']:r for r in read(OLD/'original_0.jsonl')}
    rows=[]
    for z in raw:
      rid=z['id'];task=z['task'];r=man[rid];target=gold(human(r))[task]
      e=old[rid,10];p=joint[e['id']];ev=parse(p['text'],10,'joint_list',p['eos'])[0]
      refs=dict(native=gold(native_events(e['native']))[task],o2_events=gold(ev)[task])
      text=z['text'].strip();free=text if z['eos'] and text in z['choices'] else None
      constrained=z['choices'][int(np.argmax(z['log_likelihood']))]
      rows.append(dict(id=rid,task=task,gold=target,free=free,constrained=constrained,**refs))
    lines(OUT/'qa_atomic_scored.jsonl',rows);summ={}
    for t in PROMPTS:
      rs=[r for r in rows if r['task']==t];z=dict(n=len(rs))
      for m in ('free','constrained','native','o2_events'):
        z[m]=dict(accuracy=statistics.mean(r[m]==r['gold'] for r in rs),
          paired_vs_free=paired([int(r[m]==r['gold'])-int(r['free']==r['gold']) for r in rs]))
      z['free_valid']=statistics.mean(r['free'] is not None for r in rs)
      z['class_counts']=dict(collections.Counter(r['gold'] for r in rs));summ[t]=z
    dump(OUT/'qa_atomic_summary.json',summ)
if __name__=='__main__':
    import argparse,numpy as np
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','score']);a=p.parse_args()
    (run if a.action=='run' else score_all)()
