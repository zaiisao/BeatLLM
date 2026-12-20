"""Summarize historical loss windows and compare them with free-generation diagnostics."""
import collections,json,statistics
from common import OUT,ROOT
from bundles import read
from analyze import dump
def main():
    root=ROOT/'experiments/structured_intermediate_supervision/runs'
    curves={}
    for arm in 'ABC':
        log=read(root/f'arm_{arm}/train_log.jsonl');windows=[]
        for start in range(0,len(log),50):
            rows=log[start:start+50];groups=collections.defaultdict(list)
            for r in rows:groups[r['task']].append(r)
            def stats(rs):
                return {'n':len(rs),'loss':statistics.mean(r['loss'] for r in rs),
                  'answer_loss':statistics.mean(r['ans_loss'] for r in rs),
                  'intermediate_loss':statistics.mean(r['interm_loss'] for r in rs if r['interm_loss'] is not None) if any(r['interm_loss'] is not None for r in rs) else None,
                  'clipped_fraction':statistics.mean(r['grad_norm']>1 for r in rs),'tokens':sum(r['target_tokens'] for r in rs)}
            windows.append({'end_step':start+len(rows),'all':stats(rows),'tasks':{k:stats(v) for k,v in groups.items()}})
        curves[arm]=windows
    dump(OUT/'training_windows.json',curves)
    p=OUT/'trajectory_summary.json'
    if p.exists():
        t=json.loads(p.read_text());comparison={}
        for arm,ws in curves.items():
            comparison[arm]=[]
            for w in ws:
                name=f"{arm}_{w['end_step']}";m=t.get(name,{}).get('means',{})
                comparison[arm].append({'step':w['end_step'],'window_loss':w['all']['loss'],
                    'free_tracking_f50':statistics.mean(m[k]['mean'] for k in ('beat_list_50','downbeat_list_50','joint_beat_50','joint_downbeat_50')) if m else None,
                    'free_relational_accuracy':m.get('relational_accuracy',{}).get('mean')})
        dump(OUT/'loss_vs_generation.json',comparison)
if __name__=='__main__':main()
