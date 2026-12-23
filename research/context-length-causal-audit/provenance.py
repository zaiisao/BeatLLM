"""Verify frozen checkpoints, the Qwen snapshot and implementation sources."""
from core import *
from common import O2,EXPECTED,QWEN,REV
from segments import CKPT
import platform,subprocess,transformers
import transformers.models.qwen3_5.modeling_qwen3_5 as qm
import transformers.models.qwen3_5.configuration_qwen3_5 as qc
def main():
 assert sha(O2)==EXPECTED
 et=sha(CKPT);assert et=='fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc'
 q=Path(QWEN);assert q.name==REV
 files={}
 for p in sorted(q.iterdir()):
  if p.is_file() and (p.suffix in ('.safetensors','.json','.jinja','.txt')):
   h=sha(p);files[p.name]=dict(sha256=h,bytes=p.stat().st_size)
   if p.suffix=='.safetensors' and p.is_symlink():assert h==p.resolve().name,(p.name,h)
   print('hashed',p.name,flush=True)
 paths=['beatllm/adapters/multistream.py','beatllm/model.py','beatllm/representations/temporal.py',
  'beatllm/encoders/explore_this.py','beatllm/backbones/qwen.py',
  'research/joint-tracking-mode-recovery/infer.py','research/joint-tracking-mode-recovery/segments.py',
  'research/retrieval-optimization-interference-audit/common.py',
  'experiments/joint_tracking_mode_recovery/manifest.jsonl','experiments/joint_tracking_mode_recovery/references.jsonl']
 write(D/'provenance.json',dict(o2=dict(path=str(O2),sha256=EXPECTED),explore_this=dict(path=str(CKPT),sha256=et),
   qwen_revision=REV,qwen_files=files,source_sha256={str(p):sha(p) for p in paths+[qm.__file__,qc.__file__]},
   python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,
   protocol_sha256=config(),donors_sha256=sha(D/'donors.json'),
   note='Snapshot shards verified against their content addressed blob names. Offline loader, frozen weights.'))
if __name__=='__main__':main()
