"""Measure teacher-forced intermediate and answer losses on the same continuous development crops."""
import argparse,json
from common import *
from bundles import read,enrich
from gradients import clear_rope
import gradients

def main():
    p=argparse.ArgumentParser();p.add_argument('--labels',nargs='+',default=['O2','B:250','C:250']);args=p.parse_args()
    rows=[enrich(e['row']) for e in read(OUT/'diagnostic.jsonl') if e['panel']=='relational']
    model,a,b,cfg=setup()
    with torch.no_grad(),(OUT/'teacher_forced.jsonl').open('w') as f:
        for label in args.labels:
            restore(a,label);mode='structured_B' if label.startswith('B:') else 'structured_C'
            gradients.STRUCT_MODE=mode
            for r in rows:
                clear_rope(b);inp=prompt(model,b,cfg,r,mode)
                inter,ans=gradients.targets(r);tok=b.tokenizer
                ii=tok(inter,add_special_tokens=False)['input_ids']
                aa=tok(ans,add_special_tokens=False)['input_ids']+[b.eos_token_id]
                ids=torch.tensor([ii+aa],device=inp.device)
                full=torch.cat([inp,b.embedding_layer(ids)],dim=1)
                pos=torch.arange(inp.shape[1]-1,inp.shape[1]-1+ids.shape[1],device=inp.device)
                z=b.model(inputs_embeds=full,attention_mask=torch.ones(full.shape[:2],device=inp.device,dtype=torch.long),
                    return_dict=True,logits_to_keep=pos,use_cache=False).logits.float()
                loss=torch.nn.functional.cross_entropy(z.reshape(-1,z.shape[-1]),ids.reshape(-1),reduction='none')
                f.write(json.dumps({'label':label,'example_id':r['example_id'],'recording_id':r['recording_id'],
                  'task':r['task'],'mode':mode,'intermediate_loss':float(loss[:len(ii)].mean()),
                  'answer_loss':float(loss[len(ii):].mean()),'intermediate_tokens':len(ii),'answer_tokens':len(aa)})+'\n')
                f.flush()
            print('teacher forced',label,flush=True)
if __name__=='__main__':main()
