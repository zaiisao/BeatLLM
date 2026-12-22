"""Hash only authorized development inputs, pinned checkpoints and runtime source."""
import json,hashlib,sys,subprocess,platform,os,datetime
from pathlib import Path
from timing import OLD,OUT,read,dump
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    import torch,transformers,numpy
    from common import O2,QWEN,REV,EXPECTED
    rows=read(OLD/'manifest.jsonl')
    cache={}
    for r in rows:
        for task,z in r['rows'].items():
            assert z['split']=='development' and z['corpus'].lower()!='gtzan'
            p=z['feature_cache'];expected=z['feature_cache_sha256']
            if p not in cache:cache[p]=sha(p)
            assert cache[p]==expected,(r['id'],task)
    et=Path('/disk3/jaehoon/BeatLLM-migration/artifacts/explore_this_author_fold0_v2/author_fold0.ckpt')
    assert sha(O2)==EXPECTED
    assert sha(et)=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
    q=Path(QWEN)
    files=['config.json','generation_config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json']
    runtime=['beatllm/model.py','beatllm/adapters/multistream.py','beatllm/encoders/explore_this.py',
      'beatllm/representations/temporal.py','beatllm/evaluation/parsing.py','beatllm/evaluation/continuous.py',
      'beatllm/evaluation/metrics.py','beatllm/backbones/qwen.py','scripts/eval_sis_arm.py',
      'research/joint-tracking-mode-recovery/infer.py','research/joint-tracking-mode-recovery/segments.py',
      'research/joint-tracking-mode-recovery/score.py','research/retrieval-optimization-interference-audit/common.py']
    dump(OUT/'provenance.json',dict(timestamp=datetime.datetime.now().astimezone().isoformat(),
       base=subprocess.check_output(['git','rev-parse','abbe408'],text=True).strip(),
       o2_sha256=sha(O2),explore_this_sha256=sha(et),qwen_revision=REV,
       qwen_snapshot_files={f:sha(q/f) for f in files if (q/f).exists()},
       qwen_weight_note='Pinned local snapshot revision checked by loader; weight shards not rehashed.',
       feature_cache_sha256=cache,runtime_source_sha256={f:sha(f) for f in runtime},
       runtime=dict(python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,
         numpy=numpy.__version__,cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),
         gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
       questions_sha256=hashlib.sha256(json.dumps([(r['id'],r['rows']['joint_list']['question']) for r in rows],
          ensure_ascii=False).encode()).hexdigest()))
if __name__=='__main__':main()
