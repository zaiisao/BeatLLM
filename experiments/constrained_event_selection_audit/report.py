"""Generate report from completed audit outputs. Run after analyze.py for each evidence source."""
from collections import Counter
from pathlib import Path
import json
from analyze import interval
from evaluate import ROOT, SOURCE, read, events, oracle

def load(p):
    return json.loads(p.read_text())

def pct(x):
    return '—' if x is None else f'{100*x:.1f}%'

def main():
    gt=ROOT/'gt'
    summary=load(gt/'summary_metrics.json')
    paired=load(gt/'paired_bootstrap.json')
    panel={r['index']:r for r in read(gt/'panel.jsonl')}
    data={n:{r['index']:r for r in read(gt/(n+'.jsonl'))}
          for n in ('A','B64','B256','C','D','D_constrained','E','F','D_random','E_random')}
    extra={}
    for x,y in [('C','B64'),('D_constrained','D'),('E','D_constrained')]:
        extra[x+'-'+y]=interval([int(data[x][i]['w50'])-int(data[y][i]['w50']) for i in panel],
                                [panel[i] for i in panel])
    (gt/'additional_contrasts.json').write_text(json.dumps(extra,indent=2)+'\n')
    lines=['# Constrained event-selection audit','',
      'Frozen Qwen3.5-9B, revision c202236235762e1c871ad0ccb60c8ee5ba337b9a. '
      'No training or audio encoding was performed. The 600-question panel contains 55 recordings, '
      '514 numerical targets, 86 NONE targets and 200 held-out formulations. '
      'The original E1 rows and 120 saved crop lists are joined by recording and duration, verified unique.',
      '', '## Historical evidence','',
      'The representation-comprehension audit found native timestamp anchors improve temporal grounding. '
      'Question-conditioned retrieval matched question-independent retrieval and trailed ordinary continuation. '
      'Timestamp-latent infusion preserved some numerical behavior but collapsed musical QA without separate music tokens. '
      'The matched-evidence audit found deterministic O2 event retrieval 61.2% versus direct continuous QA 45.3%. '
      'Local continuous evidence improved numerical accuracy to 58.6% for in-window targets at ±1 s, '
      'with 94/600 targets outside the window. Ground-truth text E1 scored 55.7% permissively.',
      '', '## Ground truth','',
      '| Condition | w50 | Numerical | NONE | Exact | Strict valid | Truncated | Δ vs A, 95% CI |',
      '|---|---:|---:|---:|---:|---:|---:|---|']
    for n in ('A','B64','B256','C','D','D_constrained','E','F'):
        s=summary[n]; c=paired.get(n+'-A')
        delta='—' if c is None else f"{100*c['diff']:+.1f} [{100*c['ci95'][0]:+.1f}, {100*c['ci95'][1]:+.1f}] pp"
        trunc='—' if n in ('E','F') else pct(s['truncation'])
        lines.append('| '+' | '.join([n,pct(s['w50']),pct(s['numerical_w50']),pct(s['none_accuracy']),
                      pct(s['exact']),pct(s['strict_valid']),trunc,delta])+' |')
    lines+=['','E is teacher-forced candidate scoring, F deterministic retrieval. Generation truncation is inapplicable to both. '
      'E ranks mean token log probability including EOS, with unnormalized sums also saved. '
      'The bootstrap resamples recordings with replacement, retaining all their questions, for 10,000 draws.',
      '', '## Error interpretation','',
      '1. **Output format.** A truncated 81/600 responses. Historical E1 also truncated 81, of which 79 were historically incorrect. '
      'B64 and B256 eliminate truncation on this panel. Strict scoring requires EOS and a complete answer. '
      'Historical E1 permissive w50 is 55.7%, and strict w50 is 55.3%.',
      '2. **Numerical expression.** Compare unlisted numeric outputs and strict validity in summary_metrics.json. '
      'C guarantees a listed timestamp or NONE. ID conditions bypass timestamp spelling but introduce an ID mapping task. '
      'These contrasts cannot isolate a pure numerical-expression error rate.',
      '3. **Event identification.** Wrong-type selections and eligible incorrect selections are recorded for exact event matches. '
      'ID selection remains weak even with constrained outputs. Randomized IDs are evaluated on 60 stratified questions, '
      'with chronological ordering preserved. Paired comparisons use the same subset.',
      '4. **Temporal reasoning.** Wrong-direction selections and eligible-but-incorrect selections persist with perfect evidence. '
      'The flags can overlap and exclude unparseable and unlisted answers. Nearest-downbeat has no directional constraint. '
      'The deterministic oracle reaches 600/600. C versus B64 is a useful control for the benefit beyond formatting.',
      '5. **Missing or incorrect evidence.** See the conditional native/O2 sections and their deterministic baselines. '
      'An oracle error on an imperfect list measures the effect of that list under the specified operation. '
      'It does not identify a unique cause of each model error.',
      '',f"Additional paired contrasts are in gt/additional_contrasts.json. C minus B64 is {100*extra['C-B64']['diff']:+.1f} pp "
      f"with CI [{100*extra['C-B64']['ci95'][0]:+.1f}, {100*extra['C-B64']['ci95'][1]:+.1f}].",
      '', '## Imperfect evidence']
    for ev in ('native','o2'):
        d=ROOT/ev
        if not (d/'summary_metrics.json').exists():continue
        s=load(d/'summary_metrics.json'); p=load(d/'paired_bootstrap.json')
        lines+=['',f'### {ev}', '', '| Condition | w50 | Numerical | NONE |', '|---|---:|---:|---:|']
        for n in ('F','A','B64','C'):
            if n in s:lines.append(f"| {n} | {pct(s[n]['w50'])} | {pct(s[n]['numerical_w50'])} | {pct(s[n]['none_accuracy'])} |")
        c=p.get('C-A')
        if c:lines.append(f"\nC − A: {100*c['diff']:+.1f} pp, 95% CI [{100*c['ci95'][0]:+.1f}, {100*c['ci95'][1]:+.1f}].")
    lines+=['','## Conclusion','',
      'Formatting explains a meaningful part of the free-generation deficit. Constraining timestamps gives a small additional gain '
      'over explicit formatting, while ID selection and candidate likelihood do not recover the oracle performance. '
      'The evidence supports further investigation of temporal event selection and relational operations. '
      'The large remaining errors with perfect, constrained timestamps and with IDs implicate event selection and temporal relations. '
      'The experiment does not establish that a new continuous selection '
      'mechanism will improve BeatLLM. Imperfect event lists impose an additional limitation.',
      '', '## Reproduction','',
      'Run evaluate.py and analyze.py from the repository root using the Qwen environment. '
      'See RUN.md for commands and configuration. breakdowns.json contains task, duration, corpus and formulation results. '
      'Per-question JSONL files retain raw outputs, strict flags and candidate scores where applicable.']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
