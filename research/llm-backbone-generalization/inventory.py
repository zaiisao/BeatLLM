"""Record immutable model revisions, file hashes and cached weight identities."""
import hashlib, json, re
from pathlib import Path
from train import MODELS,ROOT,sha
from score import D
REVS={'qwen9':'c202236235762e1c871ad0ccb60c8ee5ba337b9a',
      'qwen27':'37561816e66b5b9153b1b64c10968c18c1e6f4a0',
      'qwen4':'851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
      'mistral7':'c170c708c41dac9275d15a8fff4eca08d52bab71'}
def main():
    out={}
    for name,root in MODELS.items():
        p=Path(root);cfg=json.loads((p/'config.json').read_text());files={}
        for f in sorted(p.iterdir()):
            if not f.is_file() or f.name.startswith('.'):continue
            if f.suffix=='.safetensors':
                blob=f.resolve().name
                identity=blob if re.fullmatch('[0-9a-f]{64}',blob) else None
                if name in ('qwen4','mistral7'):
                    identity=sha(f)
                    meta=p/'.cache/huggingface/download'/(f.name+'.metadata')
                    if meta.exists():
                        expected=meta.read_text().splitlines()[1]
                        if re.fullmatch('[0-9a-f]{64}',expected):assert identity==expected,(f,identity,expected)
                    method='computed; checked against HF metadata when available'
                else:method='HF cache LFS blob name; weights not rehashed'
                files[f.name]=dict(bytes=f.stat().st_size,sha256=identity,method=method)
            elif f.name in ('config.json','tokenizer.json','tokenizer_config.json',
                            'model.safetensors.index.json','chat_template.jinja','tokenizer.model'):
                files[f.name]=dict(bytes=f.stat().st_size,sha256=sha(f),method='computed')
        out[name]=dict(revision=REVS[name],path=root,architecture=cfg.get('architectures'),
            text_config= {k:cfg.get('text_config',cfg).get(k) for k in ('hidden_size','num_hidden_layers')},
            files=files)
    out['canonical_o2']=dict(sha256=sha('/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/research/continuation_optimizer_audit/runs/O2/step-000250.pt'))
    tmp=D/'model_hashes.json.tmp'
    tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(D/'model_hashes.json')
if __name__=='__main__':main()
