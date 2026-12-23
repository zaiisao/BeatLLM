"""Publish completed stages and results incrementally to the dedicated branch."""
import argparse, gzip, hashlib, json, shutil, subprocess, time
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
def sync(push):
    OUT.mkdir(exist_ok=True)
    changed=False
    for p in sorted((R/'logs').glob('stage_*.jsonl')):
        dest=OUT/(p.name+'.gz')
        if not dest.exists():gz(p,dest);changed=True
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
        model=p.stem.removeprefix('diagnostic_');dest=OUT/(p.name+'.gz')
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
