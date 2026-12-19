"""Check cached candidate scores against full teacher forcing on three fixed panel rows."""
import argparse
import json
import torch
from evaluate import Runner, ROOT, read, events, prompt

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default=__import__('evaluate').MODEL)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    r=Runner(a); rows=read(ROOT/'gt/panel.jsonl')
    checks=[]
    for i in (0,151,451):
        row=rows[i]; ev=events(row['event_text'])
        mapping={f'{j+1:03d}':s for j,(s,t) in enumerate(ev)}
        candidates=['NONE',list(mapping)[0],list(mapping)[-1]]
        ids=r.encode(prompt(row,ev,'E',mapping))
        cached=r.likelihood(ids,candidates)
        for c,sc in zip(candidates,cached):
            suffix=r.tokens(c)+[r.eos]
            inp=torch.tensor([ids+suffix[:-1]],device=r.device)
            r.reset()
            logits=r.model(input_ids=inp,attention_mask=torch.ones_like(inp),
                           use_cache=False,logits_to_keep=len(suffix)).logits[0].float()
            full=float(logits.log_softmax(-1)[torch.arange(len(suffix),device=r.device),
                                              torch.tensor(suffix,device=r.device)].sum())
            checks.append(dict(index=i,candidate=c,cached=sc['logprob'],full=full,
                               abs_difference=abs(full-sc['logprob'])))
    (ROOT/'likelihood_verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Maximum absolute log-probability difference',max(c['abs_difference'] for c in checks))
if __name__=='__main__':main()
