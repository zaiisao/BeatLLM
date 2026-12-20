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
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--control',action='store_true');args=ap.parse_args()
    while not (OUT/'original_0.jsonl').exists() or sum(1 for _ in (OUT/'original_0.jsonl').open())<236:
        print('Waiting for token-preserving original generation',flush=True);time.sleep(15)
    originals={r['id']:r for r in read(OUT/'original_0.jsonl')}
    rows=read(OUT/'manifest.jsonl');st=standalone()
    chosen,cv=selection(rows)
    (OUT/'prefix_control_selection.json').write_text(json.dumps({'rule':'six lowest and six highest 30s annotated interval CV; ties by recording ID','recordings':chosen,'cv':cv},indent=2)+'\n')
    model,a,b,cfg=setup();restore(a,'O2');a.requires_grad_(False);tok=b.tokenizer;cut=2.
    path=OUT/('prefill_controls.jsonl' if args.control else 'prefill_partial.jsonl')
    done={(r['id'],r['condition'],r['audio']) for r in read(path)} if path.exists() else set()
    lookup={(r['duration_s'],r['recording_id']):r for r in rows}
    groups=collections.defaultdict(list)
    for e in rows:
        if args.control and (e['recording_id'] not in chosen or e['duration_s']!=30):continue
        for audio in (('zero','donor') if args.control else ('actual',)):
            for cond in ('replay','self','format','oracle'):
                if (e['id'],cond,audio) not in done:groups[e['duration_s'],cond,audio].append(e)
    with torch.inference_mode(),path.open('a') as f:
        for (dur,cond,audio),group in sorted(groups.items(),key=lambda z:-z[0][0]):
            size=4 if dur<20 else 2;limit=512 if dur<20 else 1200
            for j in range(0,len(group),size):
                chunk=group[j:j+size];inputs=[];meta=[]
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
                    inputs.append(make_input(model,b,cfg,r,prefix_ids=prefix,condition=audio,donor=donor))
                    meta.append((e,prefix,tail))
                ps=batch(b,inputs,limit)
                for (e,prefix,tail),p in zip(meta,ps):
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
