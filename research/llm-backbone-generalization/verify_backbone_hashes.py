"""Verify cached weight bytes against the recorded Hugging Face blob identities."""
import hashlib, json
from pathlib import Path
from train import MODELS
from score import D

def main():
    inventory=json.loads((D/'model_hashes.json').read_text())
    out={}
    for name in ('qwen9','qwen27'):
        root=Path(MODELS[name]);result={}
        for filename,meta in sorted(inventory[name]['files'].items()):
            if not filename.endswith('.safetensors'):continue
            path=root/filename;h=hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
            digest=h.hexdigest()
            if digest!=meta['sha256']:raise RuntimeError(f'Hash mismatch: {path}')
            result[filename]=dict(sha256=digest,bytes=path.stat().st_size,verified=True)
            print(name,filename,flush=True)
        if not result:raise RuntimeError('No weight shards for '+name)
        out[name]=result
    (D/'verified_cached_weight_hashes.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
