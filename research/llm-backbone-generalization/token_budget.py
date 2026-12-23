"""Count native target tokens on the identical training manifest without loading LLMs."""
import collections, json
from pathlib import Path
from transformers import AutoTokenizer
from beatllm.tasks import row_target
from train import MODELS, MANIFEST, ROOT, sha
from score import D, read

def main():
    rows=read(MANIFEST)
    dev=read(D/'dev.jsonl')
    train_ids={r['recording_id'] for r in rows}
    dev_ids={r['row']['recording_id'] for r in dev}
    assert not train_ids.intersection(dev_ids)
    assert len(rows)==3000 and all(r['split']=='train' for r in rows)
    targets=[row_target(r) for r in rows]
    output=dict(manifest_sha256=sha(MANIFEST),examples=len(rows),
                training_recordings=len(train_ids),development_recordings=len(dev_ids),
                recording_overlap=0,models={})
    counts=[]
    for name,path in MODELS.items():
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        # Training appends exactly one EOS to each native target.
        ids=tok(targets,add_special_tokens=False)['input_ids']
        lengths=[len(x)+1 for x in ids]
        by_task=collections.Counter()
        for r,n in zip(rows,lengths):by_task[r['task']]+=n
        info=dict(total_target_tokens=sum(lengths),including_eos=True,
                  cumulative={str(n):sum(lengths[:n]) for n in (250,1000,2000,3000)},
                  by_task=dict(sorted(by_task.items())))
        log=ROOT/'logs'/('train_'+name+'.jsonl')
        if log.exists():
            observed=read(log)
            assert all(r['step']==i+1 and r['target_tokens']==lengths[i] and
                       r['recording_id']==rows[i]['recording_id'] and r['task']==rows[i]['task']
                       for i,r in enumerate(observed)),name
            info['verified_logged_updates']=len(observed)
            info['verified_logged_target_tokens']=sum(r['target_tokens'] for r in observed)
        output['models'][name]=info
        counts.append([n for n in lengths])
        print(name,sum(lengths),flush=True)
        del tok,ids
    with (D/'target_token_counts.jsonl').open('w') as f:
        for i,r in enumerate(rows):
            f.write(json.dumps(dict(index=i,recording_id=r['recording_id'],task=r['task'],
                **{n:counts[j][i] for j,n in enumerate(MODELS)}))+'\n')
    (D/'token_budget.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
