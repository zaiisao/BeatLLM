import json,os,sys,datetime
from pathlib import Path
D=Path('experiments/context_length_causal_audit')
EXPECTED=dict(primary=295,standalone=590,extended=372,position=156,position_extra=96,
 history=360,factorial=96,duration=236,broad=92,surround=36,scope=36,full_history=100)
def main():
 phases={}
 for name,n in EXPECTED.items():
  p=D/(name+'_raw.jsonl');count=sum(1 for _ in p.open()) if p.exists() else 0
  phases[name]=dict(rows=count,expected=n,status='complete' if count==n else 'partial' if count else 'pending')
 for name in ('contracts','mask_layers','representation_summary','cost','provenance'):
  phases[name]=dict(status='complete' if (D/(name+'.json')).exists() else 'pending')
 if (D/'cost.json').exists():
  phases['cost']['status']='complete' if len(json.loads((D/'cost.json').read_text()))==12 else 'partial'
 jobs=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   args=(p/'cmdline').read_bytes().decode().split('\0')
   if int(p.name)!=os.getpid() and len(args)>1 and args[0].endswith('/python') and any('context-length-causal-audit/' in s and s.endswith('.py') for s in args[1:]):
    jobs.append(dict(pid=int(p.name),args=[s for s in args if s]))
  except (OSError,UnicodeDecodeError):pass
 complete=all(v['status']=='complete' for v in phases.values()) and all((D/n).exists() for n in ('REPORT.md','CAUSAL_CONCLUSIONS.md','verification.json','full_token_contrasts.json'))
 out=dict(status='complete' if complete and not jobs else 'running',updated=datetime.datetime.now().astimezone().isoformat(),phases=phases,live_jobs=jobs,
  protocol='protocol.json',resource='Two A6000 GPUs, sequential per device; frozen inference. CPU readout uses historical training features.',
  commands='research/context-length-causal-audit/README.md')
 t=D/'STATUS.json.tmp';t.write_text(json.dumps(out,indent=2)+'\n');t.replace(D/'STATUS.json')
if __name__=='__main__':main()
