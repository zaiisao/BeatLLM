"""Evaluate frozen checkpoints on frozen rows; resume at completed row boundaries."""
import argparse
import json
from pathlib import Path
from common import *

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--labels', nargs='+', default=['O2']+[f'{a}:{s}' for s in (250,50,100,150,200) for a in 'ABC'])
    p.add_argument('--manifest',type=Path,default=OUT/'diagnostic.jsonl')
    p.add_argument('--out',type=Path,default=OUT/'trajectories')
    args=p.parse_args()
    rows=[json.loads(x) for x in args.manifest.read_text().splitlines()]
    args.out.mkdir(parents=True,exist_ok=True)
    model,a,b,cfg=setup()
    for label in args.labels:
        restore(a,label)
        file=args.out/(label.replace(':','_')+'.jsonl')
        done=set()
        if file.exists():
            done={json.loads(x)['index'] for x in file.read_text().splitlines() if x.strip()}
        with file.open('a') as f:
            for i,entry in enumerate(rows):
                if i in done: continue
                row=entry['row']
                if row['split']!='development' or row['corpus'].lower()=='gtzan':
                    raise ValueError('sealed or non-development row')
                mode = ('structured_B' if label.startswith('B:') else 'structured_C' if label.startswith('C:') else 'direct') if entry['panel']=='relational' else 'direct'
                gen=generate_row(model,b,cfg,row,mode)
                f.write(json.dumps({'index':i,'label':label,'panel':entry['panel'],'mode':mode,
                    'recording_id':row['recording_id'],'duration_s':row['duration_s'],
                    'task':row['task'],'target':row['target_response'],**gen})+'\n')
                f.flush()
                print(label,i+1,len(rows),flush=True)
if __name__=='__main__': main()
