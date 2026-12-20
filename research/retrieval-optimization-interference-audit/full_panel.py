"""Freeze and evaluate full authorized development panels, reusing matching historical outputs."""
import argparse,json,hashlib,fcntl,os
from pathlib import Path
from common import *
from bundles import read
from gradients import clear_rope
from analyze import SIS,REL
BASE=Path('/disk3/jaehoon/BeatLLM-migration/artifacts')
LONG=BASE/'long_context_official'
FULL=BASE/'explore_this_author_fold0_v2/full_development_manifest.jsonl'
LEGACY=BASE/'manifests/dev_829.jsonl'
QC=ROOT/'experiments/qc_retrieval/eval'
def key(r):return (r['recording_id'],int(r['start_frame']),float(r['duration_s']),r['task'],r['question'],r['target_response'])
def freeze():
    dest=OUT/'full_manifest.jsonl'
    if dest.exists():return
    full=read(FULL);legacy=read(LEGACY)
    assert len(full)==829 and list(map(key,full))==list(map(key,legacy))
    entries=[]
    sources=[('canonical5_official_features',full)]+[(f'duration{d}',read(LONG/f'development_{d}s.jsonl')) for d in (10,20,30)]+[('relational',read(REL))]
    for panel,rows in sources:
        for r in rows:
            assert r['split']=='development' and r['corpus'].lower()!='gtzan'
            if not r['feature_cache'].endswith('.npz'):r['feature_cache']+='.npz'
            entries.append({'panel':panel,'row':r})
    dest.write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in entries))
    (OUT/'full_freeze.json').write_text(json.dumps({'sha256':sha(dest),'counts':{p:len(r) for p,r in sources},
       'official_source_sha256':sha(FULL),'legacy_row_source_sha256':sha(LEGACY),
       'note':'Official fold-0 features; all 829 ordered recording/crop/task/question/target keys match dev_829. Historical published manifest byte hash differs from these cache-rewritten files.'},indent=2)+'\n')
def selected():
    s=json.loads((OUT/'trajectory_summary.json').read_text())
    labels=['O2','A:250','B:250','C:250']
    for arm in 'ABC':
        scores=[]
        for step in (50,100,150,200):
            name=f'{arm}_{step}'
            if name not in s or s[name]['rows']!=40:raise RuntimeError('Complete trajectories before selection')
            m=s[name]['means']; get=lambda k:m[k]['mean']
            score=(get('beat_list_50')+get('downbeat_list_50')+(get('joint_beat_50')+get('joint_downbeat_50'))/2+get('relational_accuracy'))/4
            scores.append((score,-step,step))
        labels.append(f'{arm}:{max(scores)[2]}')
    (OUT/'full_selection.json').write_text(json.dumps({'rule':'Per arm maximize equal-weight mean of standalone beat F50, standalone downbeat F50, mean joint beat/downbeat F50, and relational accuracy on frozen diagnostic; earliest tie.', 'labels':labels},indent=2)+'\n')
    return labels
def historical(label,mode):
    # Historical output must match the original row's recording, task, duration, question and target.
    hist={}
    if label=='O2':
        files=[(QC/f'o2_250_dev{d}s.jsonl',read(LONG/f'development_{d}s.jsonl')) for d in (5,10,20,30)]
        files.append((QC/'o2_250_relational.jsonl',read(REL)))
    elif label in ('A:250','B:250','C:250'):
        arm=label[0]
        files=[(SIS/f'eval/arm_{arm}_dev_{d}s.jsonl',read(LONG/f'development_{d}s.jsonl')) for d in (5,10)]
        files.append((SIS/f'eval/arm_{arm}_relational_{"direct" if mode=="direct" else "struct"}.jsonl',read(REL)))
    else:files=[]
    for file,rows in files:
        if not file.exists():continue
        preds=read(file)
        assert len(preds)==len(rows),(file,len(preds),len(rows))
        for r,p in zip(rows,preds):
            assert r['recording_id']==p['recording_id'] and r['task']==p['task'] and float(r['duration_s'])==float(p['duration_s'])
            if 'question' in p:assert r['question']==p['question']
            if 'expected_answer' in p:assert r['target_response']==p['expected_answer']
            hist[key(r)]={'text':p['raw_response'],'eos':p['eos'],'truncated':p['truncated'],'source':str(file)}
    if label=='O2' and mode=='direct':
        prior=Path('/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/research/final_model_freeze')
        raw=read(prior/'raw/common/g0_5s.jsonl');rows=read(FULL)
        assert len(raw)==len(rows)==829
        for r,p in zip(rows,raw):
            assert key(r)==(p['recording_id'],int(p['start_frame']),float(p['duration_s']),p['task'],p['question'],r['target_response'])
            assert p['checkpoint_sha256']==EXPECTED and p['feature_cache_sha256']==r['feature_cache_sha256']
            assert not p['grid_values_zeroed'] and not p['grid_tokens_removed']
            # A terminated greedy output is invariant to extending its token cap.
            if p['eos'] and p['generation_tokens']<256 and key(r) not in hist:
                hist[key(r)]={'text':p['text'],'eos':p['eos'],'truncated':False,'source':str(prior/'raw/common/g0_5s.jsonl')}
    return hist
def budget(r,mode):
    dur=float(r['duration_s'])
    if mode=='structured_B':return 384 if dur>=20 else 256
    if mode=='structured_C':return 96
    if r['task'] in ('beat_list','downbeat_list','joint_list'):return 1200 if dur>=20 else 512
    return 64
def batch_generate(model,b,cfg,rows,mode,limit):
    from beatllm.backbones.qwen import decode_generation
    with torch.inference_mode():
        clear_rope(b)
        inp=[prompt(model,b,cfg,r,mode)[0] for r in rows]
        length=max(x.shape[0] for x in inp);dim=inp[0].shape[-1]
        padded=inp[0].new_zeros((len(inp),length,dim))
        mask=torch.zeros((len(inp),length),dtype=torch.long,device=padded.device)
        for i,x in enumerate(inp):
            padded[i,-len(x):]=x;mask[i,-len(x):]=1
        generated=b.model.generate(inputs_embeds=padded,attention_mask=mask,max_new_tokens=limit,
            do_sample=False,eos_token_id=b.eos_token_id,pad_token_id=b.tokenizer.pad_token_id)
        return [decode_generation(b,generated[i:i+1],limit) for i in range(len(rows))]
def safe_batch(model,b,cfg,rows,mode,limit):
    try:return batch_generate(model,b,cfg,rows,mode,limit)
    except torch.cuda.OutOfMemoryError:
        if len(rows)==1:raise
    torch.cuda.empty_cache()
    n=len(rows)//2
    return safe_batch(model,b,cfg,rows[:n],mode,limit)+safe_batch(model,b,cfg,rows[n:],mode,limit)
def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze-only',action='store_true');p.add_argument('--labels',nargs='+')
    p.add_argument('--batch-size',type=int,default=8);args=p.parse_args()
    freeze()
    if args.freeze_only:return
    labels=args.labels or selected();entries=read(OUT/'full_manifest.jsonl')
    diag=read(OUT/'diagnostic.jsonl');out=OUT/'full_predictions';out.mkdir(exist_ok=True)
    model,a,b,cfg=setup()
    batch_size=args.batch_size
    if batch_size>1:
        # Compare identical fixed O2 rows to single-item greedy decoding before using batching.
        restore(a,'O2')
        trial=([e['row'] for e in entries if e['panel']=='canonical5_official_features' and e['row']['task']=='joint_list'][:4]+
               [e['row'] for e in entries if e['panel']=='relational'][:4])
        solo=[]
        for r in trial:
            clear_rope(b);solo.append(generate_row(model,b,cfg,r,'direct',budget=64))
        bat=safe_batch(model,b,cfg,trial,'direct',64)
        parity=all(x['text']==y['text'] and x['eos']==y['eos'] for x,y in zip(solo,bat))
        (OUT/('batch_parity_gpu'+os.environ.get('CUDA_VISIBLE_DEVICES','unknown')+'.json')).write_text(json.dumps({'passed':parity,'batch_size_requested':batch_size,
          'single':[x['text'] for x in solo],'batched':[x['text'] for x in bat]},indent=2)+'\n')
        if not parity:batch_size=1
    for label in labels:
        lock=open('/tmp/beatllm-full-'+label.replace(':','_')+'.lock','a')
        fcntl.flock(lock,fcntl.LOCK_EX)
        restore(a,label)
        modes=['direct']+(['structured_'+label[0]] if label[0] in 'BC' and label!='O2' else [])
        for mode in modes:
            path=out/(label.replace(':','_')+'_'+mode+'.jsonl')
            done={r['index'] for r in read(path)} if path.exists() else set()
            hist=historical(label,mode)
            tr=OUT/'trajectories'/(label.replace(':','_')+'.jsonl');cached={}
            if tr.exists():
                for z in read(tr):
                    d=diag[z['index']]
                    if z['mode']==mode:cached[key(d['row'])]={'text':z['text'],'eos':z['eos'],'truncated':z['truncated'],'source':'trajectory'}
            pending=[]
            with path.open('a') as f:
                def write(i,g):
                    f.write(json.dumps({'index':i,'label':label,'mode':mode,**g})+'\n');f.flush()
                for i,entry in enumerate(entries):
                    r=entry['row']
                    if i in done or (mode!='direct' and entry['panel']!='relational'):continue
                    k=key(r)
                    if k in hist:write(i,hist[k])
                    elif k in cached:write(i,cached[k])
                    else:pending.append((i,r))
                groups={}
                for i,r in pending:groups.setdefault((budget(r,mode),float(r['duration_s']),r['task'] if budget(r,mode)>64 else 'qa'),[]).append((i,r))
                for (limit,dur,task_group),group in groups.items():
                    size=batch_size if dur<=10 else min(batch_size,8 if dur<=20 else 4)
                    for j in range(0,len(group),size):
                        chunk=group[j:j+size]
                        results=safe_batch(model,b,cfg,[r for _,r in chunk],mode,limit)
                        for (i,r),g in zip(chunk,results):
                            write(i,{k:g[k] for k in ('text','eos','truncated')}|{'source':'new_batched' if size>1 else 'new_single'})
                        if j%40==0:print(label,mode,dur,j,len(group),flush=True)
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
if __name__=='__main__':main()
