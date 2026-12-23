"""Continue the authorized campaign sequentially after the active 27B run."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path('/tmp/beatllm-backbone-study')
S=Path('research/llm-backbone-generalization')
PYTHON='/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python'
def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
    except FileNotFoundError:return False
def run(label,gpus,args):
    env=os.environ.copy()
    env.update(PYTHONPATH=str(Path.cwd()),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2')
    cmd=[PYTHON,str(S/'lease.py'),'--gpus',gpus,'--min-free-mib','40000','--wait','--',PYTHON,'-u',*map(str,args)]
    with (ROOT/'logs'/(label+'.stdout')).open('w') as f:
        return subprocess.call(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
def record(event,**kw):
    with (ROOT/'logs'/'campaign.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),event=event,**kw))+'\n')
    print(event,kw,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--after-pid',type=int,required=True);a=p.parse_args()
    while alive(a.after_pid):time.sleep(30)
    record('initial_run_finished')
    for name in ('qwen27','qwen9','qwen4','mistral7','o2'):
        gpu='0,2' if name=='qwen27' else '0'
        if name in ('qwen4','mistral7'):
            folder=ROOT/'models'/name
            while True:
                idx=folder/'model.safetensors.index.json'
                if idx.exists():
                    names=set(json.loads(idx.read_text())['weight_map'].values())
                    if all((folder/x).exists() for x in names):break
                elif (folder/'model.safetensors').exists():break
                record('waiting_for_snapshot',model=name);time.sleep(60)
        if name!='o2':
            dest=ROOT/'checkpoints'/name
            terminal=dest/'step-003000.pt'
            if name!='qwen27' and not terminal.exists():
                resume=(dest/'resume.pt').exists()
                args=[S/'train.py','--model',name]+(['--resume'] if resume else [])
                rc=run('train_'+name,gpu,args);record('training_finished',model=name,exit=rc)
            steps=sorted(int(x.stem.split('-')[1]) for x in dest.glob('step-*.pt'))
            if not steps:
                record('no_checkpoint',model=name);continue
            step=steps[-1]
        else:step=250
        rc=run('eval_'+name,gpu,[S/'inference.py','--model',name,'--step',step])
        record('evaluation_finished',model=name,step=step,exit=rc)
        if rc==0:
            raw=ROOT/'logs'/f'eval_{name}_{step}_full.jsonl'
            cmd=[PYTHON,str(S/'score.py'),'--raw',str(raw),'--name',name]
            env=os.environ.copy();env['PYTHONPATH']=str(Path.cwd())
            with (ROOT/'logs'/('score_'+name+'.stdout')).open('w') as f:
                rc=subprocess.call(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
            record('scoring_finished',model=name,exit=rc)
    record('campaign_finished')
if __name__=='__main__':main()
