"""Verify native chat and timestamp tokenization over the frozen study prompts."""
import hashlib, json
from transformers import AutoTokenizer
from beatllm.tasks import row_question
from train import MODELS, MANIFEST, sha
from score import D, read

def main():
    train=read(MANIFEST);dev=read(D/'dev.jsonl')
    questions=sorted({row_question(r) for r in train}|{row_question(r['row']) for r in dev})
    out=dict(train_sha256=sha(MANIFEST),dev_sha256=sha(D/'dev.jsonl'),unique_questions=len(questions),models={})
    for name,path in MODELS.items():
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        assert tok.eos_token_id is not None
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        digest=hashlib.sha256();qmin=10**9;qmax=0
        for q in questions:
            ids=tok.apply_chat_template([dict(role='user',content=q)],tokenize=True,
                         add_generation_prompt=True,enable_thinking=False)
            if hasattr(ids,'input_ids'):ids=ids.input_ids
            assert ids and isinstance(ids[0],int),(name,q)
            digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
            qmin=min(qmin,len(ids));qmax=max(qmax,len(ids))
        lengths=[]
        for frame in range(1500):
            ids=tok(f'{frame/50:.2f}:',add_special_tokens=False)['input_ids']
            assert ids,(name,frame)
            lengths.append(len(ids))
        out['models'][name]=dict(eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,
            chat_token_count_range=[qmin,qmax],chat_ids_sha256=digest.hexdigest(),
            timestamp_frames_checked=len(lengths),timestamp_token_count_range=[min(lengths),max(lengths)],
            timestamp_tokens_5s=sum(lengths[:250]),timestamp_tokens_30s=sum(lengths))
        print(name,out['models'][name],flush=True)
    (D/'tokenizer_contracts.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
