"""Render the final report from completed measurements."""
import json,statistics
from data import *
def pct(x):return f'{100*x:.2f}%' if x is not None else '—'
def main():
    s=json.loads((OUT/'summary.json').read_text());c=json.loads((OUT/'contrasts.json').read_text())
    parity=json.loads((OUT/'replay_parity.json').read_text());gate=json.loads((OUT/'segment_gate.json').read_text())
    diag=json.loads((OUT/'diagnostics.json').read_text())
    lines=['# Joint tracking mode recovery','',
      'Frozen O2-250, frozen Explore This and frozen Qwen3.5-9B. Development only. All scores below are recording-macro F50 unless noted. No training was performed.','',
      '## Decision','',(OUT/'decision.md').read_text().strip(),'',
      '## Matched results','',
      '| Condition | 5s beat / downbeat | 10s | 20s | 30s |','|---|---:|---:|---:|---:|']
    conditions=['original','fresh_original','guidance','standalone_beat','standalone_downbeat','combined','native_viterbi',
      'prefix_replay_actual_full','prefix_self_actual_full','prefix_format_actual_full','prefix_oracle_actual_full','segments_full','segments_local']
    for name in conditions:
        vals=[]
        for d in (5,10,20,30):
            z=s.get(f'{name}|canonical|{d}',{}).get('metrics',{})
            vals.append(pct(z.get('beat_f50'))+' / '+pct(z.get('downbeat_f50')))
        if any(f'{name}|canonical|{d}' in s for d in (5,10,20,30)):lines.append('| '+name+' | '+' | '.join(vals)+' |')
    lines+=['','Standalone rows show the respective event only. Oracle is diagnostic and cannot be deployed. Segment results exclude 5s because no reset is needed. Historical original and fresh original are distinct runs.','',
      '## Paired changes at 30 seconds','',
      '| Contrast | Beat F50 change [95% CI] | Downbeat F50 change [95% CI] |','|---|---:|---:|']
    for k,z in c.items():
        if not k.endswith('|30|canonical'):continue
        vals=[]
        for m in ('beat_f50','downbeat_f50'):
            v=z.get(m)
            vals.append('—' if not v else f"{100*v['difference']:+.2f} pp [{100*v['ci95'][0]:+.2f}, {100*v['ci95'][1]:+.2f}]")
        lines.append('| '+k.split('|')[0]+' | '+' | '.join(vals)+' |')
    lines+=['','## Output modes and validity','',
      '| Condition, 30s | Downbeat only | Ordinary only | Premature | Format error | Strict valid | Recoverable |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for name in ('original','fresh_original','guidance','combined','prefix_self_actual_full','segments_full','segments_local'):
        z=s.get(name+'|canonical|30')
        if not z:continue
        e=z['error_rates'];lines.append('| '+name+' | '+' | '.join(pct(x) for x in
          [e['downbeat_only'],e['ordinary_only'],e['premature'],e['format_error'],z['valid_rate'],z['recoverable_rate']])+' |')
    lines+=['','Metrical-level, phase, count and local-timing flags are overlapping heuristics, not definitive diagnoses. Their rates and per-recording labels are in summary.json and recording_scores.jsonl. Strict-only F scores, permissive parsing, F20/F70, pooled precision/recall and matched timing MAE are also saved.','',
      '## Replay and audio dependence','',
      'Replay forces the original generated token IDs through the normal cached decoding path. Full suffix equality is tested against the fresh original.']
    for k,v in parity.items():
        if k=='historical_comparison' or not k.endswith('|actual'):continue
        lines.append(f"* {k}: {v['full_equal']}/{v['n']} exact full suffixes, {v['first32_equal']}/{v['n']} first-32 matches.")
    lines+=['',f"Fresh versus historical text matched on {parity['historical_comparison']['exact_text_matches']}/{parity['historical_comparison']['n']} rows. Greedy decoding can change with batching or numerical execution. Paired intervention comparisons use the fresh baseline. The superseded prefill experiment and the initial guidance run with an escaped newline are retained for provenance and excluded from conclusions.",'',
      'Zero and donor audio controls use six low- and six high-tempo-variation recordings selected by annotated interval variability. Prefixes are held fixed across audio conditions. See diagnostics.json for paired effects and standalone/joint consistency.','',
      '## Conditional segmentation','',f"Proceed: {gate['proceed']}. Rule and measured gate values are in segment_gate.json. Five-second windows use one-second overlap and midpoint ownership. Full-context resets retain all musical tokens. Local resets re-encode each spectrogram crop with frozen Explore This and stitch in excerpt coordinates.",'',
      '## Protocol and limitations','',
      'The 59 matched development recordings are evaluated at 5, 10, 20 and 30 seconds. Original annotation seconds are hash-verified. Historical canonical recovery follows the prior joint parser, with stricter validity reported separately. Permissive extraction is a sensitivity analysis. Matching is one-to-one. The combined baseline greedily matches nearest beat/downbeat pairs within 40 ms and retains downbeat timestamps. All other timestamps are preserved. Bootstrap intervals use 20,000 paired recording resamples.','',
      'Prefix cuts are fixed at 2 seconds, independent of annotations. Oracle prefixes contain only earlier events. Suffix scores exclude all supplied events. The self-prefix full output includes its reconciled predictions. The formatting prefix contains only a newline. Generation uses greedy decoding and the historical 512/1200 token limits for short/long excerpts. Batch generation latency is amortized and excludes input assembly.']
    lines+=['','## Measured latency and token cost','',
      'Model-loaded wall time includes cached input loading, adapter and generation. Local segmentation also includes frozen audio encoding. These fixed examples have no warmup correction and are not population estimates.',
      '', '| Duration | Condition | Seconds | Input tokens | Output tokens |','|---|---|---:|---:|---:|']
    for filename in ('latency_e2e.json','segment_latency.json'):
        if not (OUT/filename).exists():continue
        for row in json.loads((OUT/filename).read_text())['rows']:
            duration=row['id'].split('|')[0]
            lines.append(f"| {duration}s | {row.get('condition',row.get('mode'))} | {row['wall_s']:.2f} | {row['input_tokens_sum']} | {row['output_tokens_sum']} |")
    lines+=['','Tempo-stratified control effects and paired intervals are in tempo_controls.json.']
    lines+=['','No confirmation or independent test data were accessed. No model checkpoints were changed. See the research README for reproduction commands.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
