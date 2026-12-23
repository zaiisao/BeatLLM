"""Run a command while holding shared per-GPU advisory locks."""
import argparse, contextlib, fcntl, json, os, subprocess, sys, time
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpus',required=True,help='comma separated physical indices')
    p.add_argument('--min-free-mib',type=int,required=True)
    p.add_argument('--wait',action='store_true')
    p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args()
    cmd=a.command[1:] if a.command[:1]==['--'] else a.command
    if not cmd: p.error('missing command')
    requested=[int(x) for x in a.gpus.split(',')]
    def inventory():
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        return {int(i.strip()):(u.strip(),int(m.strip())) for i,u,m in (line.split(',') for line in raw.splitlines())}
    root=Path('/tmp/beatllm-gpu-leases');root.mkdir(exist_ok=True)
    while True:
        stack=contextlib.ExitStack()
        try:
            inv=inventory()
            locks=[]
            for idx in sorted(requested):
                uuid,free=inv[idx]
                f=stack.enter_context((root/(uuid+'.lock')).open('a+'))
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                locks.append(f)
                if free<a.min_free_mib: raise BlockingIOError(f'{idx}: only {free} MiB free')
            inv=inventory()
            if any(inv[i][1]<a.min_free_mib for i in requested): raise BlockingIOError('memory changed')
            for f in locks:
                f.seek(0);f.truncate();json.dump(dict(pid=os.getpid(),gpus=requested,command=cmd,time=time.time()),f);f.flush()
            print('GPU lease acquired',requested,flush=True)
            env=os.environ.copy()
            env['CUDA_VISIBLE_DEVICES']=','.join(inv[i][0] for i in requested)
            return subprocess.call(cmd,env=env)
        except BlockingIOError as e:
            if not a.wait: raise
            print('Waiting for GPU lease:',e,flush=True)
        finally:
            stack.close()
        time.sleep(30)
if __name__=='__main__':sys.exit(main())
