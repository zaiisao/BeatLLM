"""Use either leased GPU for smaller models when it becomes available."""
import argparse, contextlib, fcntl, os, subprocess, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from campaign import ROOT, alive, record
from parallel_campaign import train_then_evaluate, evaluate
R=ROOT/'task_locks'
TASKS=('qwen4','mistral7')
def gpu_available(index):
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free',
                                 '--format=csv,noheader,nounits'],text=True)
    for line in raw.splitlines():
        i,u,m=(x.strip() for x in line.split(','))
        if int(i)!=index:continue
        if int(m)<40000:return False
        path=Path('/tmp/beatllm-gpu-leases')/(u+'.lock')
        with path.open('a+') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return False
        return True
    return False
def claim(name):
    R.mkdir(exist_ok=True,parents=True)
    f=(R/(name+'.lock')).open('a+')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:f.close();return None
    if (R/(name+'.done')).exists():f.close();return None
    return f
def work_remaining(gpu):
    while not all((R/(n+'.done')).exists() for n in TASKS):
        if not gpu_available(gpu):time.sleep(30);continue
        worked=False
        for name in TASKS:
            lock=claim(name)
            if lock is None:continue
            with lock:
                record('task_claimed',model=name,gpu=gpu)
                try:train_then_evaluate(name,str(gpu))
                except Exception as e:record('task_error',model=name,error=repr(e))
                (R/(name+'.done')).write_text(str(time.time()))
            worked=True;break
        if not worked:time.sleep(30)
def reference(pid):
    while alive(pid):time.sleep(30)
    evaluate('qwen9','3',3000)
    evaluate('o2','3',250)
    work_remaining(3)
def large(pid):
    while alive(pid):time.sleep(30)
    train_then_evaluate('qwen27','0,2')
def main():
    p=argparse.ArgumentParser();p.add_argument('--qwen9-lease',type=int,required=True)
    p.add_argument('--qwen27-lease',type=int,required=True);a=p.parse_args()
    R.mkdir(exist_ok=True,parents=True)
    record('adaptive_campaign_started',qwen9_lease=a.qwen9_lease,qwen27_lease=a.qwen27_lease)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(reference,a.qwen9_lease),pool.submit(large,a.qwen27_lease),
              pool.submit(work_remaining,1)]
        for f in as_completed(jobs):
            try:f.result()
            except Exception as e:record('lane_error',error=repr(e))
    record('campaign_finished')
if __name__=='__main__':main()
