"""Render compact result tables from persisted JSON summaries."""
from timing import *
def load(n):return json.loads((OUT/n).read_text())
def pct(x):return f'{100*x:.2f}'
def ci(x):return f"{100*x['difference']:+.2f} [{100*x['ci95'][0]:+.2f}, {100*x['ci95'][1]:+.2f}]"
def main():
    s=load('tracking_summary.json');c=load('tracking_contrasts.json')
    out=['# Matched result tables','', 'F scores are recording-macro percentages. Differences are percentage points with paired recording-bootstrap 95% intervals.','',
      '## Free generation','', '| Seconds | Path | Beat F20 / F50 / F70 | Downbeat F20 / F50 / F70 | Strict valid | EOS |',
      '|---:|---|---|---|---:|---:|']
    for d in (5,10,20,30):
      for m in ('fresh','A_local','B','C'):
        z=s.get(f'{d}|{m}')
        if not z:continue
        a=z['metrics'];out.append(f"| {d} | {m} | {' / '.join(pct(a['beat'+str(t)]['f']) for t in (20,50,70))} | {' / '.join(pct(a['downbeat'+str(t)]['f']) for t in (20,50,70))} | {pct(z['valid'])} | {pct(z['eos'])} |")
    out+=['','### Paired F50 changes','', '| Seconds | Comparison | Beat | Downbeat |','|---:|---|---:|---:|']
    for d in (10,20,30):
      for k in ('B_minus_fresh','B_minus_A_local','C_minus_B','A_local_minus_fresh','B_minus_native_viterbi'):
        z=c.get(f'{d}|{k}')
        if z:out.append(f"| {d} | {k} | {ci(z['beat50'])} | {ci(z['downbeat50'])} |")
    o=load('opening_summary.json');oc=load('opening_contrasts.json')
    out+=['','## Opening five seconds','', '| Path | Beat F50 | Downbeat F50 |','|---|---:|---:|']
    for p in ('A','B','C','D','NA','ND'):
      z=o[p+'|common']['metrics'];out.append(f"| {p} | {pct(z['beat50']['f'])} | {pct(z['downbeat50']['f'])} |")
    out+=['','Common-reference comparison uses all 59 recordings. The two boundary discrepancies and short/long-reference sensitivities are saved separately.','']
    for k in ('B_minus_A|common','C_minus_B|common','D_minus_C|common','o2_minus_native_context_gain'):
      z=oc[k];out.append(f"- {k} — beat {ci(z['beat50'])}; downbeat {ci(z['downbeat50'])}.")
    rc=load('range_summary.json')
    for p in ('C','D'):
      z=rc[p];out.append(f"- {p} with range instruction: beat {pct(z['macro']['beat50'])}, downbeat {pct(z['macro']['downbeat50'])}; change versus original {ci(z['minus_uninstructed']['beat50'])} / {ci(z['minus_uninstructed']['downbeat50'])}.")
    out.append(f"- Range D minus C: beat {ci(rc['D_minus_C']['beat50'])}; downbeat {ci(rc['D_minus_C']['downbeat50'])}.")
    ds=load('dense_summary.json')
    out+=['','## Fixed native skeleton, 30 seconds','', '| Timing source | Beat F20 / F50 / F70 | Downbeat F20 / F50 / F70 | Moved / total |',
      '|---|---|---|---:|']
    for m in ('identity','local_o2','grid_dense','subgrid_offsupport','subgrid_supported','c001_dense','local_grid','local_subgrid_offsupport','local_subgrid_supported','local_c001'):
      z=ds['native|'+m];a=z['macro'];mv=z['movement']
      out.append(f"| {m} | {' / '.join(pct(a['beat'+str(t)]['continuous']) for t in (20,50,70))} | {' / '.join(pct(a['downbeat'+str(t)]['continuous']) for t in (20,50,70))} | {mv['moved']} / {mv['total']} |")
    ts=load('timing_summary.json')
    out+=['','### Native-skeleton shift and permutation controls','',
       '| Source | Beat F20 / F50 | Downbeat F20 / F50 |','|---|---|---|']
    for m in ('identity','shift_-40','shift_-20','shift_+20','shift_+40','permutation_mean','full_o2'):
      z=ts['30|'+m]['macro']
      out.append(f"| {m} | {pct(z['beat20'])} / {pct(z['beat50'])} | {pct(z['downbeat20'])} / {pct(z['downbeat50'])} |")
    out+=['','### Local O2 minus matched timing controls, F20','']
    for m in ('local_grid','local_subgrid_offsupport','local_subgrid_supported','local_c001','grid_dense','c001_dense'):
      z=ds['native|local_o2']['paired'];out.append(f"- {m}: beat {ci(z['beat20'][m])}; downbeat {ci(z['downbeat20'][m])}.")
    out+=['','### O2 skeletons','', '| Skeleton | Source | Beat F20 / F50 | Downbeat F20 / F50 |','|---|---|---|---|']
    for sk in ('joint','combined'):
      for m in ('identity','local_o2','local_grid','local_subgrid_offsupport','local_subgrid_supported','local_c001'):
        z=ds[sk+'|'+m]['macro']
        out.append(f"| {sk} | {m} | {pct(z['beat20']['continuous'])} / {pct(z['beat50']['continuous'])} | {pct(z['downbeat20']['continuous'])} / {pct(z['downbeat50']['continuous'])} |")
    st=load('standalone_summary.json')
    out+=['','## Standalone versus joint, 30 seconds','', '| Path | Standalone beat / downbeat F50 | Joint beat / downbeat F50 | Agreement beat / downbeat F50 |',
      '|---|---|---|---|']
    for m,z in st.items():
      fmt=lambda obj:' / '.join(pct(obj[k]) for k in ('beat50','downbeat50'))
      out.append(f"| {m} | {fmt(z['standalone'])} | {fmt(z['joint'])} | {pct(z['agreement']['beat']['f50'])} / {pct(z['agreement']['downbeat']['f50'])} |")
    p=load('probe_paired_summary.json')
    out+=['','## Frozen probes, 24 train / 24 development crops','',
       '| Representation | Tempo MAE (BPM) | Meter accuracy / balanced | Position accuracy | Phase MAE (cycles) |',
       '|---|---:|---|---:|---:|']
    for m in ('time','random','T','G','S','R2','R4','R4_shuffled','Q8','Q16','Q24','Q32','Q32A'):
      tempo=p.get(m+'|tempo');meter=p.get(m+'|meter');pos=p.get(m+'|pos');phase=p.get(m+'|phase')
      if not tempo:continue
      out.append(f"| {m} | {tempo['mean_error']:.2f} | {pct(1-meter['mean_error'])} / {pct(meter['balanced_accuracy'])} | {pct(1-pos['recording_mean_error']) if pos else '—'} | {phase['recording_mean_error']:.3f} |" if phase else f"| {m} | {tempo['mean_error']:.2f} | {pct(1-meter['mean_error'])} / {pct(meter['balanced_accuracy'])} | — | — |")
    q=load('qa_summary.json');a=load('qa_atomic_summary.json')
    out+=['','## Free QA','', '| Condition | N | Tempo within 0.51 BPM | Tempo MAE | Exact bar list | First / modal bar |',
      '|---|---:|---:|---:|---:|---|']
    for m in ('actual','native_deterministic','o2_joint_deterministic','shuffle_subgrid','zero_music','synthetic_same','synthetic_different','different_full','different_marginal','same_marginal'):
      t=q.get(m+'|tempo');b=q.get(m+'|bars')
      if t and b:out.append(f"| {m} | {t['n']} | {pct(t['within'])} | {t['mae']:.2f} | {pct(b['exact'])} | {pct(b['first'])} / {pct(b['modal'])} |")
    out+=['','### Fixed-digit tasks','', '| Task | N | Free | Constrained | Native events | O2 events |','|---|---:|---:|---:|---:|---:|']
    for task,z in a.items():
      out.append(f"| {task} | {z['n']} | "+' | '.join(pct(z[m]['accuracy']) for m in ('free','constrained','native','o2_events'))+' |')
    st=load('qa_streams_summary.json')
    out+=['','### Stream neutralization','', '| Zeroed stream | Tempo within 0.51 BPM | Bar modal |',
      '|---|---:|---:|']
    for stream in ('transformer','grid','subgrid'):
      out.append(f"| {stream} | {pct(st[stream+'|tempo']['metrics']['within'])} | {pct(st[stream+'|bars']['metrics']['modal'])} |")
    costs=load('cost.json')+load('cost_controls.json');gg=collections.defaultdict(list)
    for r in costs:gg[r['method']].append(r)
    out+=['','## End-to-end cost','', 'Two fixed 30s examples, batch size up to four, starting from stored spectrograms. Model loading excluded. GPU peak includes resident models.','',
      '| Path | Wall seconds | Input / output tokens | Peak allocated GiB |','|---|---:|---:|---:|']
    for m,rs in gg.items():
      out.append(f"| {m} | {statistics.mean(r['wall_s'] for r in rs):.2f} | {statistics.mean(r['input_tokens'] for r in rs):.0f} / {statistics.mean(r['output_tokens'] for r in rs):.0f} | {max(r['peak_allocated_bytes'] for r in rs)/2**30:.2f} |")
    (OUT/'TABLES.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':main()
