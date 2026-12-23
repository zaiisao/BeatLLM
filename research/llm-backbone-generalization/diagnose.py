"""Small matched conditional event and prefix perturbation diagnostic."""
import argparse, json, statistics
from pathlib import Path
import torch
from train import ROOT, MODELS, load, sha
from inference import D, read, sliced, clear
from beatllm.representations.temporal import interleave_explicit_anchors, compose_question_embeddings
from scripts.eval_sis_arm import load_feature_cache

def event(t,k):return f'{t:.2f}: {k}\n'
def conditional(b,x,prefix,target):
    dev=x.device
    enc=lambda s:b.tokenizer(s,add_special_tokens=False)['input_ids']
    pre=enc(prefix) if prefix else [];ids=enc(target)
    assert ids
    p=torch.tensor([pre+ids[:-1]],device=dev,dtype=torch.long)
    seq=torch.cat((x,b.embedding_layer(p)),dim=1) if p.numel() else x
    clear(b)
    out=b.model(inputs_embeds=seq,attention_mask=torch.ones(seq.shape[:2],device=dev,dtype=torch.long),
                use_cache=False,return_dict=True,logits_to_keep=len(ids))
    logits=out.logits[0].float()
    labels=torch.tensor(ids,device=logits.device)
    lp=logits.log_softmax(-1).gather(-1,labels[:,None]).squeeze(-1)
    return dict(target_ids=ids,token_text=[b.tokenizer.decode([i]) for i in ids],
                logp=lp.cpu().tolist(),total=float(lp.sum()),mean=float(lp.mean()),prefix_ids=pre)
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True);a=p.parse_args()
    ck=ROOT/'checkpoints'/a.model/'step-003000.pt'
    state=torch.load(ck,map_location='cpu',weights_only=True)
    assert state['manifest_sha']==sha(D/'train.jsonl')
    model,adapter,b,dev=load(a.model);adapter.load_state_dict(state['adapter'])
    adapter.eval();b.model.eval()
    ids=set(json.loads((D/'diagnostic_ids.json').read_text()))
    rows=[r for r in read(D/'dev.jsonl') if r['index'] in ids and r['panel']=='matched30' and r['row']['task']=='joint_list']
    path=ROOT/'logs'/f'diagnostic_{a.model}.jsonl'
    done={(r['index'],r['position'],r['context'],r['history']) for r in read(path)} if path.exists() else set()
    with torch.inference_mode(),path.open('a') as out:
        for row in rows:
            r=row['row'];f=load_feature_cache(r['feature_cache'],device=dev)
            fl,ft,al,at=model.adapter_inputs(f)
            fm=ft<5;am=at<5
            cut=interleave_explicit_anchors(fl[fm],ft[fm],al[am],at[am],b.tokenizer,b.embedding_layer,model.anchor_config)
            q=b.chat_ids([dict(role='user',content=r['question'])],enable_thinking=False,add_generation_prompt=True)
            layouts={'global_full':model.build_input(f,r['question']).inputs_embeds,
                     'global_cut':compose_question_embeddings(cut,q,b.embedding_layer),
                     'local_cut':model.build_input(sliced(f,0,5),r['question']).inputs_embeds}
            downs=set(r['target_downbeat_frames'])
            ev=[(v/50,'DB' if v in downs else 'B') for v in r['target_frames'] if v<250]
            for pos in (1,3,5):
                if pos>=len(ev):continue
                target=event(*ev[pos]);prior=ev[:pos]
                good=''.join(event(*v) for v in prior)
                t,k=prior[-1];shift=min(t+.12,(t+ev[pos][0])/2)
                bad=''.join(event(*v) for v in prior[:-1])+event(round(shift,2),k)
                for context,x in layouts.items():
                    for history,prefix in [('correct',good),('shifted',bad)]:
                        key=(row['index'],pos,context,history)
                        if key in done:continue
                        z=conditional(b,x,prefix,target)
                        out.write(json.dumps(dict(index=row['index'],recording_id=r['recording_id'],position=pos,
                            context=context,history=history,target=target,prefix=prefix,**z))+'\n');out.flush()
            del f,layouts
        # Measure answer accessibility with the same prompt and reference answer;
        # time_only retains native timestamp anchors and zeros musical latents.
        metric_rows=[r for r in read(D/'dev.jsonl') if r['index'] in ids
                     and r['panel'] in ('meter96','phase96')]
        for row in metric_rows:
            r=row['row'];f=load_feature_cache(r['feature_cache'],device=dev)
            target=str(r['target_response'])
            for condition in ('actual','time_only'):
                key=(row['index'],0,condition,'metrical_answer')
                if key in done:continue
                x=model.build_input(f,r['question'],condition=condition).inputs_embeds
                z=conditional(b,x,'',target)
                out.write(json.dumps(dict(index=row['index'],recording_id=r['recording_id'],
                    panel=row['panel'],task=r['task'],position=0,context=condition,
                    history='metrical_answer',target=target,**z))+'\n');out.flush()
            del f
if __name__=='__main__':main()
