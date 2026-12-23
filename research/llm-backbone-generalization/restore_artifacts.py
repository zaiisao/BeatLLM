"""Restore published raw records into a new study directory for CPU reporting."""
import argparse, gzip, shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True,help='New or existing isolated study directory')
    a=p.parse_args()
    src=Path('experiments/llm_backbone_generalization/artifacts')
    logs=a.root/'logs';logs.mkdir(parents=True,exist_ok=True)
    def copy_gz(source,dest):
        if dest.exists():return
        with gzip.open(source,'rb') as f,dest.open('xb') as g:shutil.copyfileobj(f,g)
    for model in ('qwen9','qwen27','qwen4','mistral7'):
        trains=list(src.glob(model+'_train_*.jsonl.gz'))
        if trains:
            last=max(trains,key=lambda x:int(x.name.split('_')[-1].split('.')[0]))
            copy_gz(last,logs/('train_'+model+'.jsonl'))
        terminal=src/(model+'_terminal.pt')
        if terminal.exists():
            dest=a.root/'checkpoints'/model/'step-003000.pt'
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():shutil.copyfile(terminal,dest)
    for pattern in ('stage_*.jsonl.gz','eval_*.jsonl.gz','diagnostic_*.jsonl.gz',
                    'qwen9_paused_*.jsonl.gz','qwen4_switched_*.jsonl.gz','campaign.jsonl.gz'):
        for f in src.glob(pattern):copy_gz(f,logs/f.name[:-3])
if __name__=='__main__':main()
