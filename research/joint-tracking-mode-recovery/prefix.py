"""Fixed two-second prefix interventions. Ground truth is diagnostic only."""
import sys,json,collections,argparse,statistics,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'retrieval-optimization-interference-audit'))
from common import setup,restore,torch
from data import *
from score import parse
from infer import make_input,batch
def standalone():
    result={(r['id'],r['task']):r['prediction'] for r in read(OUT/'historical_standalone.jsonl')}
    for r in read(OUT/'standalone_0.jsonl'):result[r['id'],r['task']]=r
    return result
def render(ev):return ''.join(f'{t:.2f}: {k}\n' for t,k in ev)
def exact_prefix(tok,ids,cut):
    best=0
    for i in range(1,len(ids)+1):
        s=tok.decode(ids[:i],skip_special_tokens=True)
        if not s.endswith('\n'):continue
        ev,_=parse(s,cut,'joint_list',True)
        # Only completed event lines before the fixed cutoff may enter the prefix.
        if ev and len(ev)==len(s.strip().splitlines()) and all(t<cut for t,k in ev):best=i
        if any(t>=cut for t,k in parse(s,1000,'joint_list',True)[0]):break
    return ids[:best],ids[best:]
def selection(rows):
    # Stratification only, never supplied to inference.
    by={}
    for e in rows:
        if e['duration_s']==30:
            g=e['rows']['joint_list']['target_frames'];v=[b-a for a,b in zip(g,g[1:])]
            cv=statistics.pstdev(v)/statistics.mean(v) if len(v)>1 else 0
            by[e['recording_id']]=cv
    ordered=sorted(by,key=lambda k:(by[k],k))
    return ordered[:6]+ordered[-6:],by
def forced_batch(b,inputs,prefixes,limit):
    """Force prefix IDs through the normal cached generation path."""
    from transformers import LogitsProcessor,LogitsProcessorList
    import time
    class Force(LogitsProcessor):
        def __init__(self):self.initial=None
        def __call__(self,ids,scores):
            if self.initial is None:self.initial=ids.shape[1]
            step=ids.shape[1]-self.initial
            for i,prefix in enumerate(prefixes):
                token=prefix[step] if step<len(prefix) else b.eos_token_id if step>=len(prefix)+limit else None
                if token is not None:
                    scores[i,:]=-float('inf');scores[i,token]=0
            return scores
    n=max(x.shape[1] for x in inputs);dim=inputs[0].shape[-1]
    pad=inputs[0].new_zeros((len(inputs),n,dim));mask=torch.zeros((len(inputs),n),dtype=torch.long,device=pad.device)
    for i,x in enumerate(inputs):pad[i,-x.shape[1]:]=x[0];mask[i,-x.shape[1]:]=1
    from common import clear_rotary_state
    clear_rotary_state(b);torch.cuda.synchronize();start=time.perf_counter()
    gen=b.model.generate(inputs_embeds=pad,attention_mask=mask,max_new_tokens=limit+max(map(len,prefixes)),
        do_sample=False,eos_token_id=b.eos_token_id,pad_token_id=b.tokenizer.pad_token_id,
        logits_processor=LogitsProcessorList([Force()]))
    torch.cuda.synchronize();lat=time.perf_counter()-start
    out=[]
    for i,prefix in enumerate(prefixes):
        ids=gen[i].tolist()
        if b.eos_token_id in ids:ids=ids[:ids.index(b.eos_token_id)]
        assert ids[:len(prefix)]==prefix, 'forced prefix mismatch'
        suffix=ids[len(prefix):];trunc=len(suffix)>=limit
        out.append({'text':b.tokenizer.decode(suffix,skip_special_tokens=True).strip(),'token_ids':suffix,
          'eos':not trunc,'truncated':trunc,'input_tokens':inputs[i].shape[1]+len(prefix),
          'generated_tokens':len(suffix),'batch_latency_s':lat,'batch_size':len(inputs),'amortized_latency_s':lat/len(inputs)})
    return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--control',action='store_true');ap.add_argument('--shard',type=int,default=-1);args=ap.parse_args()
    while not (OUT/'original_0.jsonl').exists() or sum(1 for _ in (OUT/'original_0.jsonl').open())<236:
        print('Waiting for token-preserving original generation',flush=True);time.sleep(15)
    originals={r['id']:r for r in read(OUT/'original_0.jsonl')}
    rows=read(OUT/'manifest.jsonl');st=standalone()
    chosen,cv=selection(rows)
    (OUT/'prefix_control_selection.json').write_text(json.dumps({'rule':'six lowest and six highest 30s annotated interval CV; ties by recording ID','recordings':chosen,'cv':cv},indent=2)+'\n')
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);tok=b.tokenizer;cut=2.
    path=OUT/('prefix_controls.jsonl' if args.control else f'prefix_part{args.shard}.jsonl' if args.shard>=0 else 'prefix.jsonl')
    done={(r['id'],r['condition'],r['audio']) for r in read(path)} if path.exists() else set()
    lookup={(r['duration_s'],r['recording_id']):r for r in rows}
    groups=collections.defaultdict(list)
    for e in rows:
        if args.control and (e['recording_id'] not in chosen or e['duration_s']!=30):continue
        for audio in (('zero','donor') if args.control else ('actual',)):
            for cond in ('replay','self','format','oracle'):
                groups[e['duration_s'],cond,audio].append(e)
    with torch.inference_mode(),path.open('a') as f:
        for (dur,cond,audio),group in sorted(groups.items(),key=lambda z:-z[0][0]):
            size=4;limit=512 if dur<20 else 1200
            for j in range(0,len(group),size):
                if args.shard>=0 and (j//size)%2!=args.shard:continue
                chunk=group[j:j+size]
                if all((e['id'],cond,audio) in done for e in chunk):continue
                inputs=[];meta=[]
                for e in chunk:
                    r=e['rows']['joint_list'];orig=e['original'];donor=None
                    if audio=='donor':
                        ids=sorted(chosen);idx=ids.index(e['recording_id']);donor=lookup[dur,ids[(idx+1)%len(ids)]]['rows']['joint_list']
                    replay,tail=exact_prefix(tok,originals[e['id']]['token_ids'],cut)
                    if cond=='replay':prefix=replay
                    elif cond=='self':
                        beat,_=parse(st[e['id'],'beat_list']['text'],dur,'beat_list')
                        db,_=parse(st[e['id'],'downbeat_list']['text'],dur,'downbeat_list')
                        from score import combine
                        events=combine([t for t,k in beat],[t for t,k in db])
                        prefix=tok.encode(render([(t,k) for t,k in events if t<cut]),add_special_tokens=False)
                    elif cond=='oracle':
                        db=set(r['target_downbeat_frames'])
                        ev=[(v/50,'DB' if v in db else 'B') for v in r['target_frames'] if v/50<cut]
                        prefix=tok.encode(render(ev),add_special_tokens=False)
                    else:prefix=tok.encode('\n',add_special_tokens=False)
                    inputs.append(make_input(model,b,cfg,r,condition=audio,donor=donor))
                    meta.append((e,prefix,tail))
                ps=forced_batch(b,inputs,[z[1] for z in meta],limit)
                for (e,prefix,tail),p in zip(meta,ps):
                    if (e['id'],cond,audio) in done:continue
                    suffix=p['token_ids'];n=min(32,len(tail),len(suffix))
                    parity=(suffix[:n]==tail[:n]) if cond=='replay' and audio=='actual' and n else None
                    full=tok.decode(prefix+suffix,skip_special_tokens=True)
                    f.write(json.dumps({'id':e['id'],'condition':cond,'audio':audio,'cut_s':cut,
                      'prefix_ids':prefix,'prefix_text':tok.decode(prefix,skip_special_tokens=True),
                      'suffix_text':p['text'],'suffix_ids':suffix,'full_text':full,'replay_first32_parity':parity,
                      'replay_compared_tokens':n if cond=='replay' else 0,'eos':p['eos'],'truncated':p['truncated'],
                      **{k:p[k] for k in ('input_tokens','generated_tokens','batch_latency_s','batch_size','amortized_latency_s')}})+'\n');f.flush()
                del inputs,ps
                if j%20==0:print('prefix',dur,cond,audio,j,len(group),flush=True)
if __name__=='__main__':main()
