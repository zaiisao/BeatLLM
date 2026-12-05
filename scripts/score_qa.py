#!/usr/bin/env python3
"""Score frozen-Qwen QA outputs against the fixed manifest, keeping format and content separate."""
import argparse, collections, json, math, re
from pathlib import Path

NUM=re.compile(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")
def recover(s):
    try:
        x=json.loads(s)
        if isinstance(x,dict) and set(x)=={"answer"} and isinstance(x.get("answer"),str): return x["answer"],True
    except Exception: pass
    m=re.search(r'["\']?answer["\']?\s*:\s*["\']([^"\']*)',s,re.I)
    if m:return m.group(1),False
    return s.strip(),False
def norm(s):return re.sub(r"[^a-z0-9.+-]+"," ",str(s).lower()).strip()
def nums(s):return [float(x) for x in NUM.findall(str(s))]
def list_score(pred,gold,tol=.05001):
    p=nums(pred);g=nums(gold)
    used=set();hits=0
    for x in p:
        cand=[(abs(x-y),i) for i,y in enumerate(g) if i not in used and abs(x-y)<=tol]
        if cand:hits+=1;used.add(min(cand)[1])
    prec=hits/max(1,len(p));rec=hits/max(1,len(g));f=2*prec*rec/max(1e-12,prec+rec)
    return f, (len(p)==len(g) and hits==len(g))
def score(task,target,pred):
    if target is None: target=""
    if task in {"beat_list","downbeat_list"}:
        f,e=list_score(pred,target);return e,f
    if task=="joint_list":
        # Accept the prompt's two semantically equivalent forms:
        # `1.23: DB` and `1.23(DB)`. The frozen-Qwen panel often emits the
        # latter even though the deterministic target uses the former.
        event_pattern = r"([-+]?\d+(?:\.\d+)?)\s*(?::\s*|\(\s*)(DB|B)\s*\)?"
        pp=re.findall(event_pattern,pred,re.I)
        gg=re.findall(event_pattern,target,re.I)
        used=set();h=0
        for t,k in pp:
            c=[(abs(float(t)-float(u)),i) for i,(u,l) in enumerate(gg) if i not in used and k.upper()==l.upper() and abs(float(t)-float(u))<=.05001]
            if c:h+=1;used.add(min(c)[1])
        pr=h/max(1,len(pp));rc=h/max(1,len(gg));return len(pp)==len(gg)==h,2*pr*rc/max(1e-12,pr+rc)
    if task in {"count_beats","count_downbeats","beat_position","beats_between_downbeats","beats_per_complete_bar"}:
        if task=="beats_per_complete_bar":
            a=nums(pred);b=nums(target);ok=bool(a or b) and len(a)==len(b) and all(abs(x-y)<1e-7 for x,y in zip(a,b));return ok,float(ok)
        a=nums(pred);b=nums(target);ok=bool(a and b and abs(a[-1]-b[0])<1e-7);return ok,float(ok)
    if task in {"first_after","last_before","nearest","local_tempo","overall_tempo"}:
        a=nums(pred);b=nums(target)
        if not b:return (norm(pred)==norm(target),float(norm(pred)==norm(target)))
        tol=.05001 if task in {"first_after","last_before","nearest"} else .51
        ok=bool(a and abs(a[-1]-b[0])<=tol);return ok,float(ok)
    if task in {"count_beats_and_downbeats"}:
        a=nums(pred);b=nums(target);ok=len(a)>=2 and len(b)>=2 and a[-2:]==b[:2];return ok,float(ok)
    if task in {"last_before_is_downbeat","first_after_downbeat"}:
        if norm(pred)==norm(target) and norm(target) in {"none","insufficient"}:return True,1.0
        a=nums(pred);b=nums(target);yn=re.findall(r"\b(yes|no)\b",pred,re.I);gy=re.findall(r"\b(yes|no)\b",target,re.I)
        ok=bool(a and b and abs(a[-1]-b[0])<=.05001 and yn and gy and yn[-1].lower()==gy[-1].lower());return ok,float(ok)
    if task in {"is_downbeat","not_downbeat","same_bar"}:
        aa=re.findall(r"\b(yes|no)\b",pred,re.I);bb=re.findall(r"\b(yes|no)\b",target,re.I)
        ok=bool(aa and bb and aa[-1].lower()==bb[-1].lower());return ok,float(ok)
    if task in {"compare_tempo","tempo_trend"}:
        a=norm(pred);b=norm(target)
        def compare_label(s):
            if s in {"a","region a","interval a","first","region 1","interval 1"}: return "A"
            if s in {"b","region b","interval b","second","region 2","interval 2"}: return "B"
            if s in {"equal","same","same tempo","equal tempo"}: return "equal"
            pats=[
                ("A",r"(?:region|interval)\s+(?:a|1).{0,35}\b(?:faster|higher|quicker)\b"),
                ("B",r"(?:region|interval)\s+(?:b|2).{0,35}\b(?:faster|higher|quicker)\b"),
                ("A",r"\b(?:faster|higher|quicker)\b.{0,35}(?:region|interval)\s+(?:a|1)\b"),
                ("B",r"\b(?:faster|higher|quicker)\b.{0,35}(?:region|interval)\s+(?:b|2)\b"),
                ("A",r"\b(?:first|a)\s+(?:interval|region)?\s*(?:is|has)\s+(?:(?:the|a)\s+)?(?:faster|higher)\b"),
                ("B",r"\b(?:second|b)\s+(?:interval|region)?\s*(?:is|has)\s+(?:(?:the|a)\s+)?(?:faster|higher)\b"),
                ("A",r"\b(?:faster|higher)\b.{0,20}\b(?:first|a)\s+(?:interval|region)\b"),
                ("B",r"\b(?:faster|higher)\b.{0,20}\b(?:second|b)\s+(?:interval|region)\b"),
            ]
            found=[(re.finditer(pat,s),lab) for lab,pat in pats]
            hits=[(m.start(),lab) for it,lab in found for m in it]
            if hits:return max(hits)[1]
            if re.search(r"\b(?:equal|same tempo|same rate|neither region is faster)\b",s):return "equal"
            return ""
        def trend_label(s):
            words=[(m.start(),lab) for pat,lab in [(r"\b(?:faster|increas(?:e|ing))\b","faster"),(r"\b(?:slower|decreas(?:e|ing))\b","slower"),(r"\b(?:stable|constant|no change|unchanged)\b","stable")] for m in re.finditer(pat,s)]
            return max(words)[1] if words else ""
        label=compare_label if task=="compare_tempo" else trend_label
        x,y=label(a),label(b);ok=bool(x and x==y);return ok,float(ok)
    a=norm(pred);b=norm(target);ok=bool(b and (a==b or b in a.split()));return ok,float(ok)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    m=[json.loads(x) for x in a.manifest.open() if x.strip()];r=[json.loads(x) for x in a.raw.open() if x.strip()]
    if len(r)>len(m):raise ValueError('raw output has more rows than manifest')
    if any((x['sample_id'].split('::',1)[1] if x['sample_id'].split('::',1)[0].isdigit() else x['sample_id'])!=m[i]['sample_id'] for i,x in enumerate(r)):raise ValueError('sample order/ID mismatch')
    groups=collections.defaultdict(list); per_row=[]
    for i,x in enumerate(r):
        row=m[i];ans,strict=recover(x['raw_response']);ok,f=score(row['task'],row['target'],ans)
        if x.get('truncated'):
            ok,f=False,0.0
        groups[(row['condition'],row['task'])].append({'strict_json':int(strict),'exact':int(ok),'score':f,'eos':int(x['eos']),'truncated':int(x['truncated']),'tokens':x['generated_tokens'],'latency':x['elapsed_seconds'],'recording_id':row.get('recording_id')})
        per_row.append({'sample_id':row['sample_id'],'condition':row['condition'],'panel':row.get('panel'),'task':row['task'],'recording_id':row.get('recording_id'),'start_frame':row.get('start_frame'),'sample_key':row.get('sample_key'),'target':row.get('target'),'prediction':ans,'strict_json':int(strict),'exact':int(ok),'score':f,'eos':int(x['eos']),'truncated':int(x['truncated']),'tokens':x['generated_tokens'],'latency':x['elapsed_seconds']})
    out={}
    for (cond,task),xs in sorted(groups.items()):
        out.setdefault(cond,{})[task]={'n':len(xs),'strict_json_rate':sum(z['strict_json'] for z in xs)/len(xs),'recoverable_accuracy':sum(z['exact'] for z in xs)/len(xs),'task_score':sum(z['score'] for z in xs)/len(xs),'termination_rate':sum(z['eos'] for z in xs)/len(xs),'truncation_rate':sum(z['truncated'] for z in xs)/len(xs),'mean_tokens':sum(z['tokens'] for z in xs)/len(xs),'mean_latency_s':sum(z['latency'] for z in xs)/len(xs)}
    a.out.write_text(json.dumps({'manifest':str(a.manifest),'raw':str(a.raw),'scored_rows':len(r),'expected_rows':len(m),'by_condition_task':out,'per_row':per_row},indent=2)+'\n')
    print(a.out, len(r), '/', len(m))
if __name__=='__main__':main()
