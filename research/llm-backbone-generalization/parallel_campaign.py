"""Run matched studies in independent GPU lanes with the shared GPU leases."""
import argparse, json, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from campaign import ROOT, S, PYTHON, alive, run, record
import os, time

def evaluate(name, gpu, step):
    rc=run('eval_'+name,gpu,[S/'inference.py','--model',name,'--step',step])
    record('evaluation_finished',model=name,step=step,exit=rc,gpu=gpu)
    if rc:return
    raw=ROOT/'logs'/f'eval_{name}_{step}_full.jsonl'
    env=os.environ.copy();env['PYTHONPATH']=str(Path.cwd())
    with (ROOT/'logs'/('score_'+name+'.stdout')).open('w') as f:
        rc=subprocess.call([PYTHON,str(S/'score.py'),'--raw',str(raw),'--name',name],
                           env=env,stdout=f,stderr=subprocess.STDOUT)
    record('scoring_finished',model=name,exit=rc)

def train_then_evaluate(name,gpu):
    dest=ROOT/'checkpoints'/name
    if not (dest/'step-003000.pt').exists():
        args=[S/'train.py','--model',name]+(['--resume'] if (dest/'resume.pt').exists() else [])
        rc=run('train_'+name,gpu,args)
        record('training_finished',model=name,exit=rc,gpu=gpu)
    steps=sorted(int(x.stem.split('-')[1]) for x in dest.glob('step-*.pt'))
    if not steps:
        record('no_checkpoint',model=name);return
    evaluate(name,gpu,steps[-1])

def lane_a():
    train_then_evaluate('qwen4','1')
    train_then_evaluate('mistral7','1')

def lane_b():
    train_then_evaluate('qwen9','3')
    evaluate('o2','3',250)

def lane_c(pid):
    while alive(pid):time.sleep(30)
    train_then_evaluate('qwen27','0,2')

def main():
    p=argparse.ArgumentParser();p.add_argument('--after-pid',type=int,required=True);a=p.parse_args()
    record('parallel_campaign_started',lanes={'qwen4_mistral7':'1','qwen9_o2':'3','qwen27':'0,2'})
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(lane_a),pool.submit(lane_b),pool.submit(lane_c,a.after_pid)]
        for f in as_completed(futures):
            try:f.result()
            except Exception as e:record('lane_error',error=repr(e))
    record('campaign_finished')
if __name__=='__main__':main()
