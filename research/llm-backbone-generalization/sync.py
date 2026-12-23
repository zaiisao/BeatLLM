"""Publish completed stages and results incrementally to the dedicated branch."""
import argparse, collections, gzip, hashlib, json, shutil, statistics, subprocess, time
from pathlib import Path
R=Path('/tmp/beatllm-backbone-study')
D=Path('experiments/llm_backbone_generalization')
OUT=D/'artifacts'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def gz(src,dest):
    tmp=dest.with_suffix(dest.suffix+'.tmp')
    with src.open('rb') as a,gzip.open(tmp,'wb',compresslevel=6) as b:shutil.copyfileobj(a,b)
    tmp.replace(dest)
def stage_summary(src,dest):
    groups=collections.defaultdict(list)
    for line in src.open():
        r=json.loads(line);groups[r['panel'],r['task']].append(r)
    out={}
    for key,rows in groups.items():
        fields={'valid':lambda r:float(r['valid']),'eos':lambda r:float(r['eos'])}
        if rows[0]['metrics']:
            for metric in rows[0]['metrics']:
                fields[metric]=lambda r,k=metric:r['metrics'][k]['f']
        elif 'qa' in rows[0]:
            fields['qa_within']=lambda r:float(r['qa']['within'])
            fields['qa_exact']=lambda r:float(r['qa']['exact'])
        z=dict(n=len(rows),recordings=len({r['recording_id'] for r in rows}),macro={})
        for field,fn in fields.items():
            by=collections.defaultdict(list)
            for r in rows:by[r['recording_id']].append(fn(r))
            z['macro'][field]=statistics.mean(statistics.mean(v) for v in by.values())
        out['|'.join(key)]=z
    dest.write_text(json.dumps(out,indent=2)+'\n')
def sync(push):
    OUT.mkdir(exist_ok=True)
    changed=False
    for p in sorted((R/'logs').glob('stage_*.jsonl')):
        dest=OUT/(p.name+'.gz')
        if not dest.exists():gz(p,dest);changed=True
        summary=D/(p.stem+'_summary.json')
        if not summary.exists():stage_summary(p,summary);changed=True
    for folder in sorted((R/'checkpoints').glob('*')):
        name=folder.name
        for p in sorted(folder.glob('step-*.pt')):
            meta=OUT/(name+'_'+p.stem+'.json')
            if not meta.exists():
                meta.write_text(json.dumps(dict(model=name,checkpoint=p.name,sha256=sha(p),bytes=p.stat().st_size,
                    location=str(p)),indent=2)+'\n');changed=True
            if p.name=='step-003000.pt':
                dest=OUT/(name+'_terminal.pt')
                if not dest.exists():shutil.copyfile(p,dest);changed=True
        logs=R/'logs'/('train_'+name+'.jsonl')
        if logs.exists():
            steps=[int(x.stem.split('-')[1]) for x in folder.glob('step-*.pt')]
            if steps:
                n=max(steps);dest=OUT/(name+'_train_'+str(n)+'.jsonl.gz')
                if not dest.exists():
                    tmp=R/'logs'/'sync_train.tmp'
                    with logs.open() as src,tmp.open('w') as dst:
                        for i,line in enumerate(src):
                            if i>=n:break
                            dst.write(line)
                    gz(tmp,dest);tmp.unlink();changed=True
    campaign=R/'logs'/'campaign.jsonl'
    finished=set()
    if campaign.exists():
        for line in campaign.read_text().splitlines():
            try: event=json.loads(line)
            except json.JSONDecodeError: continue
            if event.get('event')=='diagnostic_finished':finished.add(event['model'])
    for p in sorted((R/'logs').glob('diagnostic_*.jsonl')):
        model=p.stem[len('diagnostic_'):];dest=OUT/(p.name+'.gz')
        if model in finished and not dest.exists():
            gz(p,dest);changed=True
    # Full generation files are safe to archive only after scoring succeeded.
    for name in ('qwen27','qwen9','qwen4','mistral7','o2'):
        summary=D/(name+'_summary.json')
        if summary.exists():
            candidates=sorted((R/'logs').glob('eval_'+name+'_*.jsonl'))
            if candidates:
                dest=OUT/(candidates[-1].name+'.gz')
                if not dest.exists():gz(candidates[-1],dest);changed=True
    log=R/'logs'/'campaign.jsonl'
    if log.exists():
        dest=OUT/'campaign.jsonl'
        if not dest.exists() or dest.read_bytes()!=log.read_bytes():
            shutil.copyfile(log,dest);changed=True
    if push:
        pending=subprocess.run(['git','status','--porcelain','--',str(D)],capture_output=True,text=True,check=True).stdout
        changed=changed or bool(pending)
    if changed and push:
        subprocess.run(['git','add',str(D)],check=True)
        subprocess.run(['git','add','-f',str(OUT)],check=True)
        dirty=subprocess.run(['git','diff','--cached','--quiet']).returncode
        if dirty:
            subprocess.run(['git','commit','-m','Record completed backbone study stages'],check=True)
            subprocess.run(['git','push','origin','HEAD:research/llm-backbone-generalization'],check=True)
    return changed
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--push',action='store_true');a=p.parse_args()
    while True:
        try:sync(a.push)
        except subprocess.CalledProcessError as e:print('sync git error',e,flush=True)
        if not a.watch:break
        time.sleep(60)
