"""Free-generation readout of matched, temporary updates. No updated model is saved."""
import json,random,math
from common import *
from bundles import read
from gradients import *
from analyze import equal,number,field
from summarize import event_score,answer_score

def main():
    torch.set_num_threads(2);torch.manual_seed(7);random.seed(7)
    bundle=json.loads((OUT/'bundles.json').read_text())
    train=[bundle['update'][i] for i in (0,3,4,7)]
    # Fixed short and long held-out crops, independently selected before model evaluation.
    dev=[min(bundle['evaluation'],key=lambda r:float(r['duration_s'])),max(bundle['evaluation'],key=lambda r:float(r['duration_s']))]
    model,a,b,cfg=setup()
    path=OUT/'functional_generation.jsonl'
    with path.open('w') as f:
        for label in ('O2','C:250'):
            restore(a,label);base={k:v.detach().clone() for k,v in a.state_dict().items()};before=state_hash(a)
            train_mode(b);gs=[]
            for r in train:
                g,_=gradients(model,a,b,cfg,r);gs.append(g)
            mean=avg(gs);del gs
            eval_mode(b);rng=torch.get_rng_state();crng=torch.cuda.get_rng_state_all()
            for task,direction in [('none','none')]+[(t,d) for t in ('joint_list','direct','intermediate','answer','combined') for d in ('sgd','adamw')]:
                a.load_state_dict(base);clear_rope(b)
                if task!='none':
                    params=list(a.parameters())
                    for p,g in zip(params,mean[task]):p.grad=g.to(p.device,p.dtype).clone()
                    if direction=='sgd':
                        with torch.no_grad():
                            for p in params:p.add_(p.grad,alpha=-2e-5)
                    else:
                        opt=torch.optim.AdamW(params,lr=2e-5,weight_decay=.01)
                        torch.nn.utils.clip_grad_norm_(params,1.);opt.step();opt.zero_grad(set_to_none=True)
                    for p in params:p.grad=None
                for r in dev:
                    tr=trackrow(r,'joint_list')
                    for rr,mode in ((tr,'direct'),(r,'direct'),(r,'structured_C')):
                        clear_rope(b);g=generate_row(model,b,cfg,rr,mode)
                        p={'text':g['text'],'eos':g['eos'],'truncated':g['truncated'],'mode':mode}
                        met,_=event_score(rr,p) if rr['task']=='joint_list' else answer_score(rr,p)
                        f.write(json.dumps({'label':label,'task':task,'direction':direction,'recording_id':r['recording_id'],
                            'duration_s':r['duration_s'],'readout':rr['task'],'mode':mode,**p,'metrics':met})+'\n');f.flush()
                a.load_state_dict(base);torch.set_rng_state(rng);torch.cuda.set_rng_state_all(crng);clear_rope(b)
                assert state_hash(a)==before
                print('functional generation',label,task,direction,flush=True)
            assert state_hash(a)==before
if __name__=='__main__':main()
