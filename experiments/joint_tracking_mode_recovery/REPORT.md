# Joint tracking mode recovery

Frozen O2-250, frozen Explore This and frozen Qwen3.5-9B. Development only. All scores below are recording-macro F50 unless noted. No training was performed.

## Decision

The evidence supports a real output-mode problem in some recordings, but does not yet establish a generally superior deployable recovery method. Do not promote a new default or start training.

* At 30s, self-generated prefix recovery raises beat F50 from 63.96% to 68.99% (+5.03 pp, 95% CI −0.10 to +10.34). Downbeat F50 changes from 57.34% to 57.30% (−0.05 pp, CI −5.33 to +5.02). The beat point estimate clears the 2 pp threshold, but uncertainty and the 5s downbeat decrease limit the claim. This is the most promising low-complexity candidate for further validation.
* Guidance produces strictly valid output on all 30s examples, versus 86.44% for the fresh original, yet changes beat F50 by only +2.60 pp (CI −1.15 to +6.28) and downbeat F50 by −7.73 pp (CI −14.93 to −0.92). Better formatting alone does not solve musical tracking.
* The oracle prefix improves 30s beat suffix F50 by 12.58 pp (CI +7.01 to +18.54), with no convincing downbeat gain. Oracle information is unavailable at inference. Self-prefix suffix gains are +4.88 pp (CI −0.38 to +10.37), so recovery extends beyond the supplied events, with substantial uncertainty.
* Full-context resets reduce 30s beat and downbeat F50 by 7.36 and 7.04 pp. Local re-encoding changes them by +5.00 pp (CI −0.29 to +10.46) and +0.54 pp (CI −5.70 to +6.89). Local windows beat full-context resets by 12.36 and 7.57 pp, respectively. This suggests input context length matters in this implementation. Local segmentation and self-prefix recovery have similar 30s beat scores, with wide paired intervals.
* Zeroing or swapping musical features substantially reduces self-prefix suffix scores on the bounded 12-recording control panel. In the six high-interval-variability recordings, zero and donor controls reduce beat F50 by 26.8 and 30.4 pp, respectively. The small, selected groups do not establish broad generalization. See tempo_controls.json for paired intervals.
* Historical deterministic combination gives 68.37% beat and 63.07% downbeat F50 against historical original 64.32% and 57.76%. These differ from the retrospective figures supplied in the request. The exact source of that discrepancy could not be established. Combination requires two standalone generations. Native Explore This decoding scores 75.99% and 65.93%.
* Correct prefixes and the disappearance of downbeat-only output support an autoregressive contribution. Remaining local timing and event-count errors, and the limited downbeat gains, show that output-mode recovery is incomplete. Historical and fresh greedy outputs differ on some rows, so intervention effects are paired against fresh generation. These development results remain exploratory.

## Matched results

| Condition | 5s beat / downbeat | 10s | 20s | 30s |
|---|---:|---:|---:|---:|
| original | 67.33% / 58.68% | 70.11% / 57.49% | 67.56% / 55.34% | 64.32% / 57.76% |
| fresh_original | 67.01% / 57.65% | 70.42% / 58.07% | 67.61% / 55.49% | 63.96% / 57.34% |
| guidance | 68.72% / 53.43% | 65.26% / 49.47% | 66.17% / 51.05% | 66.55% / 49.61% |
| standalone_beat | 66.33% / — | 69.92% / — | 68.92% / — | 66.04% / — |
| standalone_downbeat | — / 56.30% | — / 59.16% | — / 59.58% | — / 63.07% |
| combined | 66.77% / 56.30% | 70.64% / 59.16% | 69.87% / 59.58% | 68.37% / 63.07% |
| native_viterbi | 66.29% / 54.04% | 71.96% / 59.28% | 74.82% / 62.42% | 75.99% / 65.93% |
| prefix_replay_actual_full | 67.01% / 57.65% | 70.42% / 58.07% | 67.61% / 55.49% | 63.99% / 57.31% |
| prefix_self_actual_full | 66.35% / 54.82% | 70.83% / 57.80% | 69.76% / 54.42% | 68.99% / 57.30% |
| prefix_format_actual_full | 51.57% / 43.60% | 62.11% / 51.05% | 65.31% / 52.29% | 51.66% / 44.48% |
| prefix_oracle_actual_full | 87.05% / 77.24% | 81.87% / 68.78% | 79.30% / 63.88% | 77.93% / 58.86% |
| segments_full | — / — | 62.31% / 51.03% | 63.71% / 52.56% | 56.60% / 50.31% |
| segments_local | — / — | 67.21% / 54.74% | 68.66% / 55.49% | 68.95% / 57.88% |

Standalone rows show the respective event only. Oracle is diagnostic and cannot be deployed. Segment results exclude 5s because no reset is needed. Historical original and fresh original are distinct runs.

## Paired changes at 30 seconds

| Contrast | Beat F50 change [95% CI] | Downbeat F50 change [95% CI] |
|---|---:|---:|
| guidance minus fresh_original | +2.60 pp [-1.15, +6.28] | -7.73 pp [-14.93, -0.92] |
| combined minus original | +4.05 pp [-1.08, +9.15] | +5.32 pp [-1.11, +11.61] |
| native_viterbi minus original | +11.67 pp [+6.79, +16.68] | +8.18 pp [+2.51, +13.86] |
| segments_full minus fresh_original | -7.36 pp [-12.35, -2.13] | -7.04 pp [-12.44, -1.66] |
| segments_local minus fresh_original | +5.00 pp [-0.29, +10.46] | +0.54 pp [-5.70, +6.89] |
| segments_local minus segments_full | +12.36 pp [+9.26, +15.35] | +7.57 pp [+3.15, +12.01] |
| prefix_replay_actual_suffix minus fresh_original_suffix | +0.03 pp [+0.00, +0.10] | -0.03 pp [-0.09, +0.00] |
| prefix_replay_actual_full minus fresh_original | +0.03 pp [+0.00, +0.09] | -0.03 pp [-0.09, +0.00] |
| prefix_self_actual_suffix minus fresh_original_suffix | +4.88 pp [-0.38, +10.33] | -0.19 pp [-5.88, +5.38] |
| prefix_self_actual_full minus fresh_original | +5.03 pp [-0.10, +10.34] | -0.05 pp [-5.33, +5.02] |
| prefix_format_actual_suffix minus fresh_original_suffix | -12.39 pp [-22.03, -3.36] | -12.17 pp [-21.49, -3.41] |
| prefix_format_actual_full minus fresh_original | -12.29 pp [-21.77, -3.41] | -12.86 pp [-21.70, -4.56] |
| prefix_oracle_actual_suffix minus fresh_original_suffix | +12.58 pp [+7.14, +18.42] | -1.86 pp [-8.68, +4.64] |
| prefix_oracle_actual_full minus fresh_original | +13.97 pp [+8.68, +19.70] | +1.52 pp [-4.57, +7.37] |
| segments_full minus prefix_self_actual_full | -12.39 pp [-16.32, -8.34] | -6.99 pp [-12.64, -1.28] |
| segments_local minus prefix_self_actual_full | -0.03 pp [-3.49, +3.65] | +0.58 pp [-5.81, +7.06] |

## Output modes and validity

| Condition, 30s | Downbeat only | Ordinary only | Premature | Format error | Strict valid | Recoverable |
|---|---:|---:|---:|---:|---:|---:|
| original | 8.47% | 5.08% | 20.34% | 6.78% | 93.22% | 100.00% |
| fresh_original | 6.78% | 5.08% | 20.34% | 13.56% | 86.44% | 100.00% |
| guidance | 8.47% | 20.34% | 16.95% | 0.00% | 100.00% | 100.00% |
| combined | 0.00% | 0.00% | 23.73% | 1.69% | 98.31% | 100.00% |
| prefix_self_actual_full | 0.00% | 1.69% | 23.73% | 0.00% | 100.00% | 100.00% |
| segments_full | 0.00% | 0.00% | 13.56% | 50.85% | 49.15% | 100.00% |
| segments_local | 0.00% | 0.00% | 8.47% | 1.69% | 98.31% | 100.00% |

Metrical-level, phase, count and local-timing flags are overlapping heuristics, not definitive diagnoses. Their rates and per-recording labels are in summary.json and recording_scores.jsonl. Strict-only F scores, permissive parsing, F20/F70, pooled precision/recall and matched timing MAE are also saved.

## Replay and audio dependence

Replay forces the original generated token IDs through the normal cached decoding path. Full suffix equality is tested against the fresh original.
* 30|actual: 58/59 exact full suffixes, 59/59 first-32 matches.
* 20|actual: 59/59 exact full suffixes, 59/59 first-32 matches.
* 10|actual: 59/59 exact full suffixes, 59/59 first-32 matches.
* 5|actual: 59/59 exact full suffixes, 59/59 first-32 matches.

Fresh versus historical text matched on 128/236 rows. Greedy decoding can change with batching or numerical execution. Paired intervention comparisons use the fresh baseline. The superseded prefill experiment and the initial guidance run with an escaped newline are retained for provenance and excluded from conclusions.

Zero and donor audio controls use six low- and six high-tempo-variation recordings selected by annotated interval variability. Prefixes are held fixed across audio conditions. See diagnostics.json for paired effects and standalone/joint consistency.

## Conditional segmentation

Proceed: True. Rule and measured gate values are in segment_gate.json. Five-second windows use one-second overlap and midpoint ownership. Full-context resets retain all musical tokens. Local resets re-encode each spectrogram crop with frozen Explore This and stitch in excerpt coordinates.

## Protocol and limitations

The 59 matched development recordings are evaluated at 5, 10, 20 and 30 seconds. Original annotation seconds are hash-verified. Historical canonical recovery follows the prior joint parser, with stricter validity reported separately. Permissive extraction is a sensitivity analysis. Matching is one-to-one. The combined baseline greedily matches nearest beat/downbeat pairs within 40 ms and retains downbeat timestamps. All other timestamps are preserved. Bootstrap intervals use 20,000 paired recording resamples.

Prefix cuts are fixed at 2 seconds, independent of annotations. Oracle prefixes contain only earlier events. Suffix scores exclude all supplied events. The self-prefix full output includes its reconciled predictions. The formatting prefix contains only a newline. Generation uses greedy decoding and the historical 512/1200 token limits for short/long excerpts. Batch generation latency is amortized and excludes input assembly.

## Measured latency and token cost

Model-loaded wall time includes cached input loading, adapter and generation. Local segmentation also includes frozen audio encoding. These fixed examples have no warmup correction and are not population estimates.

| Duration | Condition | Seconds | Input tokens | Output tokens |
|---|---|---:|---:|---:|
| 5s | original | 2.66 | 1559 | 41 |
| 5s | guidance | 1.84 | 1612 | 41 |
| 5s | standalone_combined | 3.78 | 3119 | 86 |
| 5s | self_prefix | 6.55 | 4706 | 127 |
| 30s | original | 6.97 | 10134 | 114 |
| 30s | guidance | 10.63 | 10187 | 222 |
| 30s | standalone_combined | 16.04 | 20269 | 290 |
| 30s | self_prefix | 26.77 | 30410 | 505 |
| 30s | full | 37.33 | 81291 | 377 |
| 30s | local | 16.27 | 11565 | 370 |

Tempo-stratified control effects and paired intervals are in tempo_controls.json.

No confirmation or independent test data were accessed. No model checkpoints were changed. See the research README for reproduction commands.
