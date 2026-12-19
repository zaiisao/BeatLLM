"""Frozen Qwen event selection audit. Run from repository root with --help."""
import argparse
import copy
import json
import math
import random
import re
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path('experiments/constrained_event_selection_audit')
SOURCE = Path('experiments/matched_evidence_audit')
MODEL = '/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a'
REV = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'

def read(path):
    return [json.loads(s) for s in path.open() if s.strip()]

def write(path, rows):
    with path.open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

def events(text):
    if text.strip() == 'NONE':
        return []
    out = []
    for line in text.splitlines():
        m = re.fullmatch(r'\s*(\d+\.\d+)\s*:?\s*(DB|B)\s*', line)
        if not m:
            raise ValueError(f'Invalid event: {line!r}')
        out.append((m[1], m[2]))
    return out

def oracle(task, ref, ev):
    t = round(ref * 50) / 50
    pool = [(float(s), s) for s, typ in ev if typ == 'DB' or task in ('first_after','last_before')]
    if task in ('first_after','next_downbeat'):
        vals = [p for p in pool if p[0] > t + 1e-6]
        return min(vals)[1] if vals else 'NONE'
    if task in ('last_before','previous_downbeat'):
        vals = [p for p in pool if p[0] < t - 1e-6]
        return max(vals)[1] if vals else 'NONE'
    if task == 'nearest_downbeat':
        return min(pool, key=lambda p: (abs(p[0]-t), p[0]))[1] if pool else 'NONE'
    raise ValueError(task)

def strict(text, kind, eos):
    if not eos:
        return None
    s = text.strip()
    if s == 'NONE':
        return s
    pattern = r'\d{3}' if kind == 'id' else r'\d+\.\d{2}'
    return s if re.fullmatch(pattern, s) else None

def permissive(text):
    if text.strip().upper() == 'NONE':
        return 'NONE'
    m = re.search(r'(-?\d+(?:\.\d+)?)', text)
    return m.group(1) if m else None

def score(row, answer, ev, valid, raw, eos, ids=None):
    target = row['expected_answer']
    mapped = answer
    if ids is not None and answer != 'NONE':
        mapped = ids.get(answer) if answer is not None else None
    valid = bool(valid and mapped is not None)
    def correct(v, tol):
        if v is None:
            return False
        if target == 'NONE' or v == 'NONE':
            return target == v
        try:
            return abs(float(v)-float(target)) <= tol + 1e-8
        except ValueError:
            return False
    exact = valid and correct(mapped, 1e-8)
    w50 = valid and correct(mapped, .05)
    chosen = next(((s, typ) for s, typ in ev if mapped not in (None, 'NONE') and abs(float(s)-float(mapped)) < 1e-8), None)
    wrong_type = bool(chosen and row['task'] not in ('first_after','last_before') and chosen[1] != 'DB')
    ref = round(float(row['reference_time_s'])*50)/50
    direction = bool(chosen and ((row['task'] in ('first_after','next_downbeat') and float(chosen[0]) <= ref + 1e-6) or
                                  (row['task'] in ('last_before','previous_downbeat') and float(chosen[0]) >= ref - 1e-6)))
    perm = permissive(raw) if ids is None else mapped
    return dict(answer=mapped, strict_valid=valid, exact=bool(exact), w50=bool(w50),
                truncated=not eos, wrong_type=wrong_type, wrong_direction=direction,
                eligible_incorrect=bool(chosen and not wrong_type and not direction and not w50),
                unlisted_numeric=bool(valid and mapped != 'NONE' and chosen is None),
                permissive_w50=bool(correct(perm,.05)))

def prompt(row, ev, condition, mapping):
    dur = row['duration_s']
    if condition in ('A','B64','B256','C'):
        evidence = row['event_text'] or 'NONE'
        p = f'Events in this {dur:g}-second excerpt (timestamp: DB for downbeat, B for beat):\n{evidence}\n\n{row["question"]}'
        if condition != 'A':
            p += '\nReturn exactly one timestamp with two decimal places or NONE. No explanation.'
    else:
        reverse = {v:k for k,v in mapping.items()}
        evidence = '\n'.join(f'{reverse[s]} | {s} | {t}' for s,t in ev) or 'NONE'
        p = (f'Events in this {dur:g}-second excerpt (ID | timestamp | type, DB for downbeat, B for beat):\n'
             f'{evidence}\n\n{row["question"]}\nReturn exactly the event ID or NONE. No explanation.')
    return p

class Restrict:
    def __init__(self, candidates, start):
        self.start = start
        self.trie = {}
        for seq in candidates:
            node = self.trie
            for tok in seq:
                node = node.setdefault(tok, {})
    def __call__(self, input_ids, scores):
        result = torch.full_like(scores, -float('inf'))
        for i, ids in enumerate(input_ids[:, self.start:].tolist()):
            node = self.trie
            for token in ids:
                node = node.get(token, {})
            allowed = list(node)
            if not allowed:
                raise RuntimeError('Constrained decoding left the candidate trie')
            result[i, allowed] = scores[i, allowed]
        return result

class Runner:
    def __init__(self, args):
        from transformers import AutoTokenizer, AutoModelForImageTextToText
        self.tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True).to(args.device).eval()
        self.model.requires_grad_(False)
        self.device = args.device
        self.eos = self.tok.eos_token_id
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos
    def reset(self):
        m = getattr(self.model, 'model', None)
        if hasattr(m, 'rope_deltas'):
            m.rope_deltas = None
    def encode(self, p):
        ids = self.tok.apply_chat_template([dict(role='user',content=p)], tokenize=True,
                                           add_generation_prompt=True, enable_thinking=False)
        if hasattr(ids, 'input_ids'):
            ids = ids.input_ids
        return torch.as_tensor(ids, dtype=torch.long).flatten().tolist()
    def tokens(self, s):
        return self.tok.encode(s, add_special_tokens=False)
    def padded(self, seqs):
        n = max(map(len,seqs))
        ids = torch.tensor([[self.pad]*(n-len(s))+s for s in seqs], device=self.device)
        mask = torch.tensor([[0]*(n-len(s))+[1]*len(s) for s in seqs], device=self.device)
        return ids, mask
    @torch.inference_mode()
    def generate(self, prompts, candidates, cap):
        from transformers import LogitsProcessorList
        ids, att = self.padded(prompts)
        processors = LogitsProcessorList()
        if candidates is not None:
            # A common trie is unsafe across rows. Build a row-specific processor.
            tries = [Restrict([self.tokens(c)+[self.eos] for c in cs], ids.shape[1]) for cs in candidates]
            eos_id = self.eos
            class PerRow:
                def __call__(self, input_ids, scores):
                    out = torch.full_like(scores, -float('inf'))
                    for i, tr in enumerate(tries):
                        node = tr.trie
                        for t in input_ids[i,tr.start:].tolist():
                            node = node.get(t,{})
                        if not node:
                            # Finished rows are padded by generate.
                            out[i, eos_id] = 0
                        else:
                            allowed = list(node)
                            out[i, allowed] = scores[i, allowed]
                    return out
            processors.append(PerRow())
        self.reset()
        out = self.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=cap,
                                  do_sample=False, eos_token_id=self.eos, pad_token_id=self.pad,
                                  logits_processor=processors, use_cache=True)
        result = []
        for seq in out[:,ids.shape[1]:].tolist():
            eos = self.eos in seq
            content = seq[:seq.index(self.eos)] if eos else seq
            result.append((self.tok.decode(content, skip_special_tokens=True).strip(), eos, content))
        return result
    @torch.inference_mode()
    def likelihood(self, prompt_ids, candidates):
        # Prefill once, replicate the frozen KV/recurrent cache for candidates.
        seqs = [self.tokens(c)+[self.eos] for c in candidates]
        ids, att = self.padded([prompt_ids])
        self.reset()
        pre = self.model(input_ids=ids, attention_mask=att, use_cache=True, logits_to_keep=1)
        first = pre.logits[0,-1].float().log_softmax(-1)
        cache = pre.past_key_values
        cache.reorder_cache(torch.zeros(len(seqs), dtype=torch.long, device=self.device))
        maxlen = max(len(s)-1 for s in seqs)
        sums = []
        if maxlen:
            suffix = torch.tensor([s[:-1]+[self.pad]*(maxlen-len(s)+1) for s in seqs], device=self.device)
            mask = torch.ones((len(seqs), len(prompt_ids)+maxlen), dtype=torch.long, device=self.device)
            self.reset()
            out = self.model(input_ids=suffix, attention_mask=mask, past_key_values=cache,
                             use_cache=False, logits_to_keep=0).logits.float().log_softmax(-1)
        for i, seq in enumerate(seqs):
            value = float(first[seq[0]])
            if len(seq)>1:
                value += float(out[i,torch.arange(len(seq)-1,device=self.device),
                                   torch.tensor(seq[1:],device=self.device)].sum())
            sums.append(dict(candidate=candidates[i], token_ids=seq, logprob=value,
                             mean_logprob=value/len(seq)))
        return sums

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model',default=MODEL)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--seed',type=int,default=20261219)
    p.add_argument('--evidence',choices=['gt','native','o2'],default='gt')
    p.add_argument('--conditions',default='A,B64,B256,C,D,D_constrained,E,F,D_random,E_random')
    a = p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    crops = {(r['recording_id'],float(r['duration_s'])):r for r in read(SOURCE/'matched_crop_events.jsonl')}
    source = read(SOURCE/'E1.jsonl')
    panel = []
    for i,r in enumerate(source):
        crop = crops[r['recording_id'],float(r['duration_s'])]
        panel.append(dict(index=i, start_frame=crop['start_frame'],
            **{k:r[k] for k in ('recording_id','corpus','duration_s','task','held_out_formulation',
                                'reference_time_s','question','expected_answer')},
            event_text=crop[a.evidence+'_joint_text']))
    assert len(panel)==600
    dest = ROOT/a.evidence
    dest.mkdir(exist_ok=True)
    write(dest/'panel.jsonl',panel)
    (dest/'config.json').write_text(json.dumps(dict(vars(a),revision=REV,temperature='greedy',
          original_cap=64,large_cap=256,bootstrap_seed=20261218,bootstrap_resamples=10000,
          likelihood='mean token log probability including EOS; sums also saved',
          random_id_subset='3 seeded rows per task and duration, 60 total; per-row ID permutation'),indent=2)+'\n')
    conditions = a.conditions.split(',')
    runner = None
    for condition in conditions:
        file = dest/(condition+'.jsonl')
        if file.exists() and len(read(file)) == (60 if condition.endswith('_random') else 600):
            print('Already complete',condition,flush=True)
            continue
        if condition != 'F' and runner is None:
            runner = Runner(a)
        if condition.endswith('_random'):
            groups = {}
            for r in panel:
                groups.setdefault((r['task'], r['duration_s']), []).append(r)
            rng = random.Random(a.seed)
            subset = [r for key in sorted(groups) for r in rng.sample(groups[key], 3)]
        else:
            subset = panel
        items = []
        for r in subset:
            ev = events(r['event_text'])
            labels = [f'{i+1:03d}' for i in range(len(ev))]
            if condition.endswith('_random'):
                random.Random(a.seed+r['index']).shuffle(labels)
            mapping = dict(zip(labels,[s for s,t in ev]))
            kind = 'id' if condition.startswith(('D','E')) else 'time'
            candidates = (list(mapping) if kind=='id' else [s for s,t in ev])+['NONE']
            item = dict(row=r,ev=ev,mapping=mapping,kind=kind,candidates=candidates)
            if condition != 'F':
                item['ids'] = runner.encode(prompt(r,ev,condition,mapping))
            items.append(item)
        if condition == 'F':
            records = []
            for x in items:
                r=x['row']; ans=oracle(r['task'],r['reference_time_s'],x['ev'])
                records.append(dict(index=r['index'],raw=ans,eos=True,**score(r,ans,x['ev'],True,ans,True)))
            if a.evidence=='gt':
                assert all(r['exact'] for r in records), 'Ground truth oracle mismatch'
            write(file,records)
            continue
        items.sort(key=lambda x:len(x['ids']))
        records=[]
        with file.open('w',buffering=1) as f:
            for start in range(0,len(items),a.batch_size):
                batch=items[start:start+a.batch_size]
                if condition in ('E','E_random'):
                    outputs=[]
                    for x in batch:
                        scores=runner.likelihood(x['ids'],x['candidates'])
                        best=max(scores,key=lambda s:s['mean_logprob'])['candidate']
                        outputs.append((best,True,[],scores))
                else:
                    constrained=condition in ('C','D_constrained')
                    result=runner.generate([x['ids'] for x in batch],
                        [x['candidates'] for x in batch] if constrained else None,
                        256 if condition=='B256' else 64)
                    outputs=[(s,e,t,None) for s,e,t in result]
                for x,(raw,eos,tokens,scores) in zip(batch,outputs):
                    ans=strict(raw,x['kind'],eos)
                    mapping=x['mapping'] if x['kind']=='id' else None
                    scored=score(x['row'],ans,x['ev'],ans is not None,raw,eos,mapping)
                    rec=dict(index=x['row']['index'],raw=raw,eos=eos,token_ids=tokens,**scored)
                    if scores is not None:
                        rec['candidate_scores']=scores
                    f.write(json.dumps(rec)+'\n')
                    records.append(rec)
                if start % (a.batch_size*10)==0:
                    print(a.evidence,condition,len(records),'/',len(items),flush=True)
        print('Finished',a.evidence,condition,flush=True)

if __name__=='__main__':
    main()
