"""Matched adapter-only training. All text models are frozen and loaded in BF16."""
import argparse, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import QwenBackbone, load_qwen
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig
from beatllm.tasks import row_question, row_target
from scripts.eval_sis_arm import load_feature_cache

ROOT=Path('/tmp/beatllm-backbone-study')
MODELS={
 'qwen9':'/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a',
 'qwen27':'/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0',
 'qwen4':str(ROOT/'models/qwen4'),
 'mistral7':str(ROOT/'models/mistral7'),
}
MANIFEST=Path('experiments/llm_backbone_generalization/train.jsonl')
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def load(name):
    n=torch.cuda.device_count()
    if not n: raise RuntimeError('CUDA required')
    mapping='balanced' if n>1 else {'':0}
    kw=dict(max_memory={i:'42000MiB' for i in range(n)}) if n>1 else {}
    if name.startswith('qwen'):
        b=load_qwen(MODELS[name],dtype='bfloat16',device_map=mapping,local_files_only=True,**kw)
    else:
        tok=AutoTokenizer.from_pretrained(MODELS[name],local_files_only=True)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        llm=AutoModelForCausalLM.from_pretrained(MODELS[name],dtype=torch.bfloat16,
                    device_map=mapping,local_files_only=True,**kw)
        b=QwenBackbone(llm,tok,MODELS[name],None,torch.bfloat16)
    b.freeze()
    if n>1 and any(str(v) in ('cpu','disk') for v in getattr(b.model,'hf_device_map',{}).values()):
        raise RuntimeError('Unexpected CPU/disk offload; use sufficient GPUs')
    dev=b.embedding_layer.weight.device
    torch.manual_seed(20261223)
    a=FullResolutionRhythmAdapter(llm_dim=int(b.embedding_layer.weight.shape[1])).to(dev)
    m=BeatLLM(a,b,AnchorConfig(),temporal_mode='explicit_anchor')
    return m,a,b,dev

def response_loss(model,b,features,question,ids):
    # Integer suffix selection keeps indices on the final layer's device when
    # Accelerate places the output head on a different GPU from the input.
    for module in b.model.modules():
        if 'rope_deltas' in module.__dict__:module.__dict__['rope_deltas']=None
    prompt=model.build_input(features,question)
    target=b.embedding_layer(ids)
    seq=torch.cat((prompt.inputs_embeds,target),dim=1)
    mask=torch.cat((prompt.attention_mask,torch.ones_like(ids)),dim=1)
    output=b.model(inputs_embeds=seq,attention_mask=mask,return_dict=True,
                   use_cache=False,logits_to_keep=ids.shape[1]+1)
    logits=output.logits[:,:-1,:]
    return torch.nn.functional.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),
                                               ids.to(logits.device).reshape(-1)),prompt

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--steps',type=int,default=3000)
    a0=p.parse_args();seed_all(20261223)
    rows=[json.loads(x) for x in MANIFEST.open() if x.strip()]
    assert len(rows)==3000 and all(r['split']=='train' and r['corpus'].lower()!='gtzan' for r in rows)
    out=ROOT/'checkpoints'/a0.model;out.mkdir(parents=True,exist_ok=True)
    log=ROOT/'logs'/('train_'+a0.model+'.jsonl')
    model,adapter,b,dev=load(a0.model)
    print(json.dumps(dict(model=a0.model,device=str(dev),gpus=torch.cuda.device_count(),
          width=int(b.embedding_layer.weight.shape[1]),parameters=sum(p.numel() for p in adapter.parameters()),
          manifest_sha=sha(MANIFEST))),flush=True)
    assert not any(p.requires_grad for p in b.model.parameters())
    b.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    b.model.train()
    for mod in b.model.modules():
        if isinstance(mod,torch.nn.Dropout):mod.eval()
    b.model.config.use_cache=False
    adapter.train()
    opt=torch.optim.AdamW(adapter.parameters(),lr=2e-5,weight_decay=.01)
    import math
    def lr(s):
        if s<75:return (s+1)/75
        return .5*(1+math.cos(math.pi*(s-75)/max(1,a0.steps-75)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr)
    start=0
    if a0.resume:
        ck=torch.load(out/'resume.pt',map_location='cpu',weights_only=False)
        assert ck['manifest_sha']==sha(MANIFEST) and ck['steps']==a0.steps
        adapter.load_state_dict(ck['adapter']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler'])
        start=ck['step'];torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
    elif (out/'resume.pt').exists() or (log.exists() and log.stat().st_size):
        raise RuntimeError('Existing run: use --resume')
    for i in range(torch.cuda.device_count()):torch.cuda.reset_peak_memory_stats(i)
    with log.open('a' if start else 'w') as f:
        for i in range(start,a0.steps):
            r=rows[i];t=time.perf_counter()
            feat=load_feature_cache(r['feature_cache'],device=dev)
            if r.get('source_duration_s',5)>5:
                from local_features import sliced
                start=float(r['window_start_s']);feat=sliced(feat,start,start+5)
            target=b.tokenizer(row_target(r),add_special_tokens=False)['input_ids']+[b.eos_token_id]
            ids=torch.tensor([target],device=dev,dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            loss,prompt=response_loss(model,b,feat,row_question(r),ids)
            if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss at {i}')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.)
            if not torch.isfinite(norm):raise FloatingPointError(f'nonfinite gradient at {i}')
            opt.step();sched.step()
            torch.cuda.synchronize(dev)
            rec=dict(step=i+1,loss=float(loss.detach()),grad_norm=float(norm),seconds=time.perf_counter()-t,
                prompt_tokens=prompt.inputs_embeds.shape[1],target_tokens=len(target),
                recording_id=r['recording_id'],task=r['task'],duration_s=r['duration_s'],
                peak_gib=[torch.cuda.max_memory_allocated(j)/2**30 for j in range(torch.cuda.device_count())])
            f.write(json.dumps(rec)+'\n');f.flush()
            del prompt,loss,feat,ids
            if (i+1)%250==0 or i+1==a0.steps:
                state=dict(adapter=adapter.state_dict(),step=i+1,model=a0.model,manifest_sha=sha(MANIFEST),steps=a0.steps)
                dest=out/f'step-{i+1:06d}.pt'
                torch.save(state,str(dest)+'.tmp');os.replace(str(dest)+'.tmp',dest)
                state.update(optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all())
                torch.save(state,str(out/'resume.tmp'));os.replace(out/'resume.tmp',out/'resume.pt')
                print('checkpoint',i+1,sha(dest),flush=True)
                if i+1 in (250,1000,2000,3000):
                    from stage import run as stage_run
                    if stage_run(model,adapter,b,dev,a0.model,i+1):
                        print('Prespecified catastrophic failure at update',i+1,flush=True)
                        break
            if (i+1)%25==0:print(a0.model,i+1,rec['loss'],round(rec['seconds'],2),flush=True)
if __name__=='__main__':main()
