"""Shared frozen-model diagnostic helpers. No checkpoint writes."""
import hashlib
import json
from pathlib import Path
import sys
import torch

ROOT = Path('/disk3/jaehoon/BeatLLM-paper-release')
O2 = Path('/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/research/continuation_optimizer_audit/runs/O2/step-000250.pt')
RUNS = ROOT / 'experiments/structured_intermediate_supervision/runs'
OUT = Path('experiments/retrieval_optimization_interference_audit')
QWEN = '/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a'
REV = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
EXPECTED = '36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import load_qwen, generate
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig, compose_question_embeddings, interleave_explicit_anchors
from beatllm.training import load_checkpoint
from scripts.eval_sis_arm import load_feature_cache, format_hint

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def checkpoint(label):
    if label == 'O2': return O2
    arm, step = label.split(':')
    return RUNS / ('arm_' + arm) / f'step-{int(step):06d}.pt'

def setup():
    if sha(O2) != EXPECTED: raise RuntimeError('O2 hash mismatch')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    b = load_qwen(QWEN, revision=REV, dtype='bfloat16', device_map='cuda:0', local_files_only=True)
    b.freeze()
    a = FullResolutionRhythmAdapter(transformer_dim=1024, grid_dim=101, subgrid_dim=536,
          llm_dim=int(b.embedding_layer.weight.shape[1]), width=256, heads=8, layers=2).to('cuda:0')
    cfg = AnchorConfig(frame_rate_hz=50.0, decimals=2, coordinate_version='v2_crop_relative')
    model = BeatLLM(a, b, cfg, temporal_mode='explicit_anchor', anchor_embedding_mode='native')
    assert sum(p.numel() for p in a.parameters()) == 3139066
    assert not any(p.requires_grad for p in b.model.parameters())
    return model, a, b, cfg

def restore(a, label):
    load_checkpoint(checkpoint(label), adapter=a, mode='weights_only', strict=True, map_location='cuda:0')
    a.eval()

def prompt(model, b, cfg, row, mode='direct', prefix=''):
    q = row.get('question') or row.get('instruction')
    if mode != 'direct': q += format_hint(row['task'], mode)
    f = load_feature_cache(row['feature_cache'], device='cuda:0')
    fl, ft, al, at = model.adapter_inputs(f)
    m = interleave_explicit_anchors(fl, ft, al, at, b.tokenizer, b.embedding_layer, cfg)
    ids = b.chat_ids([{'role':'user','content':q}], enable_thinking=False, add_generation_prompt=True)
    inp = compose_question_embeddings(m, ids, b.embedding_layer)
    if prefix:
        ids = b.tokenizer(prefix, add_special_tokens=False, return_tensors='pt')['input_ids'].to(inp.device)
        inp = torch.cat([inp, b.embedding_layer(ids)], dim=1)
    return inp

def clear_rotary_state(b):
    for m in b.model.modules():
        if 'rope_deltas' in m.__dict__:m.__dict__['rope_deltas']=None

def generate_row(model, b, cfg, row, mode='direct', prefix='', budget=None):
    dur = float(row.get('crop_duration_s', row['duration_s']))
    if budget is None:
        budget = (384 if dur >= 20 else 256) if mode == 'structured_B' else (96 if mode == 'structured_C' else
                 ((1200 if dur >= 20 else 512) if row['task'] in {'beat_list','downbeat_list','joint_list'} else 64))
    with torch.inference_mode():
        clear_rotary_state(b)
        inp = prompt(model,b,cfg,row,mode,prefix)
        return generate(b,inp,attention_mask=torch.ones(inp.shape[:2],device=inp.device,dtype=torch.long),
                        max_new_tokens=budget,do_sample=False)
