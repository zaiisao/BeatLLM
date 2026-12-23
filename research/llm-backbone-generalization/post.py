"""Run prespecified diagnostics after the full campaign and summarize measured results."""
import argparse, json, subprocess, time
from pathlib import Path
from campaign import ROOT,S,PYTHON,alive,run,record
D=Path('experiments/llm_backbone_generalization')
def main():
    p=argparse.ArgumentParser();p.add_argument('--after-pid',type=int,required=True);a=p.parse_args()
    while alive(a.after_pid):time.sleep(30)
    if not (D/'qwen9_summary.json').exists():
        record('diagnostics_no_matched_reference');return
    ref=json.loads((D/'qwen9_summary.json').read_text())
    def quality(s):
        z=s.get('canonical5_official_features|A|joint_list',{}).get('metrics',{})
        return (z.get('beat50',{}).get('f',0)+z.get('downbeat50',{}).get('f',0))/2
    selected=['qwen9']
    for m in ('qwen27','qwen4','mistral7'):
        path=D/(m+'_summary.json')
        if path.exists() and (ROOT/'checkpoints'/m/'step-003000.pt').exists():
            s=json.loads(path.read_text())
            if quality(s)>=quality(ref):selected.append(m)
    (D/'diagnostic_selection.json').write_text(json.dumps(dict(rule='Reference plus terminal models with canonical joint mean beat/downbeat F50 at least reference',selected=selected),indent=2)+'\n')
    for m in selected:
        rc=run('diagnose_'+m,'0,2' if m=='qwen27' else '0',[S/'diagnose.py','--model',m])
        record('diagnostic_finished',model=m,exit=rc)
    subprocess.run([PYTHON,str(S/'diagnostic_summary.py')],check=True)
    subprocess.run([PYTHON,str(S/'compare.py')],check=True)
    subprocess.run([PYTHON,str(S/'report.py')],check=True)
if __name__=='__main__':main()
