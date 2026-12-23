"""Verify coverage and publish results after the study's postprocessor exits."""
import argparse, collections, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path
from campaign import ROOT, S, PYTHON, alive
D=Path('experiments/llm_backbone_generalization')
def read(p):
    with p.open() as f:return [json.loads(x) for x in f if x.strip()]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--after-pid',type=int,required=True);p.add_argument('--sync-pid',type=int,required=True)
    a=p.parse_args()
    while alive(a.after_pid):time.sleep(30)
    if alive(a.sync_pid):
        os.kill(a.sync_pid,signal.SIGTERM)
        while alive(a.sync_pid):time.sleep(1)
    for tmp in (D/'artifacts').glob('*.tmp'):tmp.unlink()
    subprocess.run([sys.executable,str(S/'sync.py'),'--push'],check=True)
    manifest=read(D/'dev.jsonl')
    expected={(r['index'],m) for r in manifest for m in
              (['A','B'] if float(r['row']['duration_s'])>5 else ['A'])}
    problems=[];models={}
    for name in ('qwen9','qwen27','qwen4','mistral7','o2'):
        summary=D/(name+'_summary.json')
        candidates=sorted((ROOT/'logs').glob('eval_'+name+'_*.jsonl'))
        if not summary.exists() or not candidates:
            problems.append(name+': missing full evaluation');continue
        raw=candidates[-1];rows=read(raw);keys=[(r['index'],r['mode']) for r in rows]
        missing=expected-set(keys);extra=set(keys)-expected
        if missing or extra or len(keys)!=len(set(keys)):
            problems.append(name+': incomplete or duplicate evaluation')
        item=dict(rows=len(rows),expected=len(expected),missing=len(missing),extra=len(extra),
                  duplicates=len(keys)-len(set(keys)),raw_sha256=sha(raw))
        if name!='o2':
            log=ROOT/'logs'/('train_'+name+'.jsonl')
            tr=read(log) if log.exists() else []
            item['updates']=len(tr)
            if not tr or [r['step'] for r in tr]!=list(range(1,len(tr)+1)):
                problems.append(name+': training log is not contiguous')
            if len(tr)!=3000:
                item['early_stop']=True
                problems.append(name+': terminal exposure incomplete; inspect stop criterion')
            terminal=ROOT/'checkpoints'/name/'step-003000.pt'
            if terminal.exists():item['terminal_sha256']=sha(terminal)
        models[name]=item
    status=json.loads((D/'STATUS.json').read_text())
    if status.get('status')!='measured':problems.append('report did not mark full study measured')
    for path in ('REPORT.md','TABLES.md','PROTOCOL.md','MODEL_INVENTORY.md','EXECUTION.md',
                 'learning_curves.json','compute_curves.json','paired_comparisons.json',
                 'diagnostic_summary.json'):
        if not (D/path).exists():problems.append('missing '+path)
    result=dict(coverage=models,problems=problems,verified=not problems)
    (D/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    subprocess.run(['git','add',str(D)],check=True)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:
        subprocess.run(['git','commit','-m','Verify backbone study coverage and final artifacts'],check=True)
    subprocess.run(['git','push','origin','HEAD:research/llm-backbone-generalization'],check=True)
    local=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/research/llm-backbone-generalization'],text=True).split()[0]
    print(json.dumps(dict(local=local,remote=remote,match=local==remote,problems=problems)),flush=True)
    if local!=remote or problems:sys.exit(1)
if __name__=='__main__':main()
