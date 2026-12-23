"""Continue the study without using GPU 3, which is reserved for PhysMARD."""
import argparse, fcntl, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from campaign import ROOT, alive, record
from adaptive_campaign import gpu_available
from parallel_campaign import train_then_evaluate, evaluate
TASKS=('qwen9','qwen4','mistral7','o2')
LOCKS=ROOT/'reserved_task_locks'

def claim(name):
    LOCKS.mkdir(exist_ok=True,parents=True)
    f=(LOCKS/(name+'.lock')).open('a+')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:f.close();return None
    if (LOCKS/(name+'.done')).exists():f.close();return None
    return f

def worker(gpu,after=None):
    if after:
        while alive(after):time.sleep(30)
    while not all((LOCKS/(n+'.done')).exists() for n in TASKS):
        if not gpu_available(gpu):time.sleep(30);continue
        for name in TASKS:
            lock=claim(name)
            if lock is None:continue
            with lock:
                record('reserved_task_claimed',model=name,gpu=gpu)
                try:
                    if name=='o2':evaluate(name,str(gpu),250)
                    else:train_then_evaluate(name,str(gpu))
                except Exception as e:record('reserved_task_error',model=name,error=repr(e))
                (LOCKS/(name+'.done')).write_text(str(time.time()))
            break
        else:time.sleep(30)

def main():
    p=argparse.ArgumentParser();p.add_argument('--after-large',type=int,required=True);a=p.parse_args()
    LOCKS.mkdir(exist_ok=True,parents=True)
    record('reserved_campaign_started',excluded_gpu=3,after_large=a.after_large)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(worker,1),pool.submit(worker,0,a.after_large)]
        for f in as_completed(jobs):
            try:f.result()
            except Exception as e:record('reserved_lane_error',error=repr(e))
    record('campaign_finished')
if __name__=='__main__':main()
