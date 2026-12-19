# Constrained event-selection audit

Frozen Qwen3.5-9B, revision c202236235762e1c871ad0ccb60c8ee5ba337b9a. No training or audio encoding was performed. The 600-question panel contains 55 recordings, 514 numerical targets, 86 NONE targets and 200 held-out formulations. The original E1 rows and 120 saved crop lists are joined by recording and duration, verified unique.

## Historical evidence

The representation-comprehension audit found native timestamp anchors improve temporal grounding. Question-conditioned retrieval matched question-independent retrieval and trailed ordinary continuation. Timestamp-latent infusion preserved some numerical behavior but collapsed musical QA without separate music tokens. The matched-evidence audit found deterministic O2 event retrieval 61.2% versus direct continuous QA 45.3%. Local continuous evidence improved numerical accuracy to 58.6% for in-window targets at ±1 s, with 94/600 targets outside the window. Ground-truth text E1 scored 55.7% permissively.

## Ground truth

| Condition | w50 | Numerical | NONE | Exact | Strict valid | Truncated | Δ vs A, 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|
| A | 55.0% | 50.6% | 81.4% | 55.0% | 86.5% | 13.5% | — |
| B64 | 62.2% | 58.4% | 84.9% | 62.2% | 100.0% | 0.0% | +7.2 [+3.9, +10.6] pp |
| B256 | 62.2% | 58.4% | 84.9% | 62.2% | 100.0% | 0.0% | +7.2 [+3.9, +10.6] pp |
| C | 63.2% | 58.8% | 89.5% | 63.2% | 100.0% | 0.0% | +8.2 [+5.0, +11.5] pp |
| D | 36.3% | 26.8% | 93.0% | 36.3% | 67.5% | 0.0% | -18.7 [-24.6, -12.6] pp |
| D_constrained | 46.3% | 38.1% | 95.3% | 46.3% | 100.0% | 0.0% | -8.7 [-14.3, -2.9] pp |
| E | 50.5% | 43.4% | 93.0% | 50.5% | 100.0% | — | -4.5 [-9.7, +0.8] pp |
| F | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +45.0 [+40.2, +49.9] pp |

E is teacher-forced candidate scoring, F deterministic retrieval. Generation truncation is inapplicable to both. E ranks mean token log probability including EOS, with unnormalized sums also saved. The bootstrap resamples recordings with replacement, retaining all their questions, for 10,000 draws.

## Error interpretation

1. **Output format.** A truncated 81/600 responses. Historical E1 also truncated 81, of which 79 were historically incorrect. B64 and B256 eliminate truncation on this panel. Strict scoring requires EOS and a complete answer. Historical E1 permissive w50 is 55.7%, and strict w50 is 55.3%.
2. **Numerical expression.** Compare unlisted numeric outputs and strict validity in summary_metrics.json. C guarantees a listed timestamp or NONE. ID conditions bypass timestamp spelling but introduce an ID mapping task. These contrasts cannot isolate a pure numerical-expression error rate.
3. **Event identification.** Wrong-type selections and eligible incorrect selections are recorded for exact event matches. ID selection remains weak even with constrained outputs. Randomized IDs are evaluated on 60 stratified questions, with chronological ordering preserved. Paired comparisons use the same subset.
4. **Temporal reasoning.** Wrong-direction selections and eligible-but-incorrect selections persist with perfect evidence. The flags can overlap and exclude unparseable and unlisted answers. Nearest-downbeat has no directional constraint. The deterministic oracle reaches 600/600. C versus B64 is a useful control for the benefit beyond formatting.
5. **Missing or incorrect evidence.** See the conditional native/O2 sections and their deterministic baselines. An oracle error on an imperfect list measures the effect of that list under the specified operation. It does not identify a unique cause of each model error.

Additional paired contrasts are in gt/additional_contrasts.json. C minus B64 is +1.0 pp with CI [+0.3, +1.8].

## Imperfect evidence

### native

| Condition | w50 | Numerical | NONE |
|---|---:|---:|---:|
| F | 66.2% | 64.2% | 77.9% |
| A | 39.0% | 32.5% | 77.9% |
| B64 | 44.8% | 38.7% | 81.4% |
| C | 45.2% | 38.7% | 83.7% |

C − A: +6.2 pp, 95% CI [+3.8, +8.4].

### o2

| Condition | w50 | Numerical | NONE |
|---|---:|---:|---:|
| F | 61.3% | 58.8% | 76.7% |
| A | 37.8% | 30.2% | 83.7% |
| B64 | 42.3% | 36.0% | 80.2% |
| C | 42.8% | 36.2% | 82.6% |

C − A: +5.0 pp, 95% CI [+2.7, +7.4].

## Conclusion

Formatting explains a meaningful part of the free-generation deficit. Constraining timestamps gives a small additional gain over explicit formatting, while ID selection and candidate likelihood do not recover the oracle performance. The evidence supports further investigation of temporal event selection and relational operations. The large remaining errors with perfect, constrained timestamps and with IDs implicate event selection and temporal relations. The experiment does not establish that a new continuous selection mechanism will improve BeatLLM. Imperfect event lists impose an additional limitation.

## Reproduction

Run evaluate.py and analyze.py from the repository root using the Qwen environment. See RUN.md for commands and configuration. breakdowns.json contains task, duration, corpus and formulation results. Per-question JSONL files retain raw outputs, strict flags and candidate scores where applicable.
