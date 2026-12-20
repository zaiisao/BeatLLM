# BeatLLM retrieval and optimization interference audit

| Confirmed mechanism | Supporting evidence | Contradictory evidence | Remaining uncertainty | Next action |
|---|---|---|---|---|
| Structured answers depend on supplied intermediate events on the diagnostic panel. | B-250 and C-250 oracle answers scored 70% and 75%, versus 45% and 60% with free structured generation. Altered prefixes produced 0% accuracy for both. | Correct prefixes still leave errors, and O2 did not improve with oracle prefixes. | Four recordings support these interventions. The cause of population-wide tracking degradation remains unresolved. | Do not launch further adapter training on this evidence. |

## Interpretation

1. **Why additional training degraded tracking.** Matched gradients show some negative alignments, but temporary updates do not establish persistent cross-objective harm. Objective scale, clipping and AdamW preconditioning differ. Historical optimizer trajectories are unavailable in the fresh-state interventions. Tracking changes should be interpreted alongside the paired full-panel results below.
2. **Why structured reasoning failed to transfer.** Teacher-forced answer loss is low when the intermediate tokens are supplied. At C-250, both neighboring events were correct in only 28% of the historical 600 questions, although answers were correct in 91.07% of cases with both neighbors correct. The model can use supplied information more reliably than it can retrieve it.
3. **Musical retrieval.** Retrieval is meaningful but incomplete. Deterministic retrieval from O2 joint outputs achieved 42.00% both-neighbor accuracy and native Explore This achieved 47.17%, versus 28.00% for compact structured output. Incorrect intermediate predictions can still yield a correct final answer.
4. **Autoregression.** Correct prefixes can improve suffix tracking, particularly in the sampled long excerpt. Omitted, inserted and displaced prefixes do not consistently worsen results relative to the correct prefix. Only two recordings were tested, with duration confounded with recording, so the population contribution of error propagation remains uncertain.
5. **Representation accessibility.** Matched probes and stream interventions show changes across checkpoints and layers, with mixed direction. At adapter output R4, beat AP was 0.485 for O2, 0.486 for A-250, 0.491 for B-250 and 0.487 for C-250. This does not establish destruction of musical information. Fixed and refitted probes help separate basis shifts from accessibility changes, but neither proves what Qwen uses.
6. **Frozen Qwen.** The architecture remains a useful reference for continuous musical input. The evidence does not justify another broad adapter-only optimization campaign. The existing interface retains native timestamp anchors and musical streams.
7. **Next experiment.** No new training is justified by the present causal evidence. If further diagnosis is authorized, the smallest useful step is to replicate the matched correct and corrupted prefix intervention across more disjoint development recordings, with identical suffix budgets. This would test whether the observed effect generalizes before changing any model.

### Full-panel evidence and limits

On the canonical five-second panel, O2 scored 0.7913 standalone beat F50 and 0.6925 downbeat F50. A-250 scored 0.7849 and 0.6930, B-250 0.7882 and 0.6966, and C-250 0.7851 and 0.7110. Thus tracking did not uniformly collapse. The C-250 downbeat recording-macro change was +0.0185, 95% CI [-0.0048, +0.0439], while its joint beat change was -0.0153 [-0.0435, +0.0114]. B-200 joint downbeat declined by -0.0426 [-0.0750, -0.0109]. Selected early checkpoints did not show a consistent advantage over terminal checkpoints. A-100 had lower standalone beat F50 than A-250 by -0.0229 [-0.0401, -0.0076].

Direct relational accuracy rose from 45.17% for O2 to 51.67%, 48.67% and 48.67% for A/B/C-250. C-250 structured generation reached 52.50%, with both neighbors correct in 28.00%. Its same-checkpoint structured-minus-direct recording-macro difference was +0.0421 [0.0003, 0.0797]. B-250 structured accuracy was 46.33% and both-intermediate correctness was 25.67%. These results support a limited structured-answer benefit for C, with substantial retrieval errors remaining.

The matched gradients included both positive and negative alignments. At O2 the mean joint/direct cosine was +0.038 and joint/intermediate was -0.040 across four training recordings. At B-250 joint/intermediate was +0.161. In the fresh-state AdamW intervention, the O2 joint update reduced joint and direct losses by 0.0090 and 0.0152 while increasing intermediate loss by 0.0089. These local results do not establish that directional interference caused the historical tracking changes. The clipping and preconditioning variants are retained in the raw measurements.

All five phases use development diagnostics and existing training annotations or checkpoints. The full-panel estimates do not establish independent-test performance. The gradient and prefix samples are small, and the prefix comparisons are sensitive to the chosen recording, generation budget and cut position. No persistent training or architecture changes were made.

## Provenance and scope

The model uses frozen Qwen3.5-9B at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, frozen Explore This features and the existing 3,139,066-parameter adapter. O2-250 and all 15 A/B/C milestone hashes are recorded in `inventory.json`. The O2 hash matches the canonical SHA-256. No updated checkpoints are saved. All model changes in the gradient diagnostic are temporary and restoration is hash-verified.

The diagnostic panel was frozen by metadata hash before checkpoint scoring. It has 40 rows from four recordings, with all five tracking/tempo tasks and five relational tasks represented at each duration. Each duration has one distinct corpus, so duration and corpus are confounded. The update bundles use four distinct training recordings, and the loss readout uses four separate development recordings. This small panel supports exploratory contrasts. The 829-row five-second panel and 10/20/30-second development panels are summarized separately. The official-feature 829 rows match the legacy row keys, while the cache-rewritten files have different byte hashes. See `full_freeze.json`.

## Historical verification

Arm C over 600 questions gives previous 49.33%, next 48.83%, both 28.00%, answer consistency 86.67%, and 91.07% answer accuracy when both neighbors are correct. Deterministic retrieval from O2 and native lists gives 42.00% and 47.17% both-neighbor accuracy.

| Arm | Tracking | Tempo/bar | Relational | Tokens | Clipped | Mean relational answer loss |
|---|---:|---:|---:|---:|---:|---:|
| A | 75 | 50 | 125 | 14885 | 87.20% | 0.5568 |
| B | 75 | 50 | 125 | 36866 | 69.60% | 0.0445 |
| C | 75 | 50 | 125 | 18154 | 89.60% | 0.0618 |

The training target audit checked 125 relational rows. 4 reference timestamps coincide with an event. 122 targets can be derived from strict neighbors and 123 agree exactly with the quantized annotation operation. All 125 supplied intermediate fields match their quantized annotations. One nearest-event target is at the reference itself. Two target/annotation differences are 20 ms. Historical targets were preserved.

## Checkpoint trajectories

F50 values below are row means on the fixed diagnostic, with joint beat and downbeat shown separately. Full details, validity, truncation, F20/F70, precision, recall and timing errors are in `trajectory_summary.json`. Training windows are in `training_windows.json` and `loss_vs_generation.json`.

| Checkpoint | Beat | Downbeat | Joint beat | Joint downbeat | Relational |
|---|---:|---:|---:|---:|---:|
| O2 | 67.77% | 57.78% | 44.90% | 66.25% | 40.00% |
| A_50 | 60.50% | 61.11% | 35.28% | 52.78% | 55.00% |
| A_100 | 70.38% | 61.11% | 44.50% | 60.00% | 65.00% |
| A_150 | 70.79% | 56.62% | 54.26% | 63.85% | 60.00% |
| A_200 | 68.87% | 52.78% | 53.33% | 60.00% | 65.00% |
| A_250 | 68.87% | 57.32% | 45.46% | 64.55% | 65.00% |
| B_50 | 67.74% | 56.62% | 37.34% | 42.63% | 40.00% |
| B_100 | 50.24% | 61.11% | 28.49% | 41.15% | 45.00% |
| B_150 | 53.54% | 61.11% | 37.43% | 34.23% | 50.00% |
| B_200 | 66.85% | 61.11% | 47.91% | 32.63% | 45.00% |
| B_250 | 67.54% | 61.11% | 47.91% | 32.63% | 45.00% |
| C_50 | 59.60% | 57.78% | 44.33% | 67.14% | 55.00% |
| C_100 | 51.24% | 59.03% | 42.82% | 53.57% | 60.00% |
| C_150 | 70.38% | 56.62% | 58.94% | 62.94% | 50.00% |
| C_200 | 63.14% | 56.62% | 50.36% | 62.94% | 60.00% |
| C_250 | 63.14% | 56.62% | 58.94% | 62.94% | 60.00% |

## Full development panels

Canonical five-second row-mean quantized F50 and relational strict accuracy. The full summary also separates recording macro, pooled counts, continuous predictions against hash-verified unquantized crop annotations, and task/duration/corpus/formulation groups. Paired recording-bootstrap intervals are in `full_paired.json`.

| System | Beat | Downbeat | Joint beat | Joint downbeat | Relational |
|---|---:|---:|---:|---:|---:|
| A_100_direct | 76.19% | 69.54% | 78.39% | 66.67% | 51.00% |
| A_250_direct | 78.49% | 69.30% | 78.88% | 66.93% | 51.67% |
| B_200_direct | 78.59% | 69.21% | 78.19% | 65.04% | 48.50% |
| B_200_structured_B | — | — | — | — | 46.33% |
| B_250_direct | 78.82% | 69.66% | 79.02% | 66.35% | 48.67% |
| B_250_structured_B | — | — | — | — | 46.33% |
| C_150_direct | 78.83% | 70.09% | 78.80% | 67.29% | 48.67% |
| C_150_structured_C | — | — | — | — | 52.67% |
| C_250_direct | 78.51% | 71.10% | 77.71% | 68.57% | 48.67% |
| C_250_structured_C | — | — | — | — | 52.50% |
| O2_direct | 79.13% | 69.25% | 79.24% | 69.29% | 45.17% |

### Paired changes from O2

Recording-macro differences with paired 95% recording-bootstrap intervals. The five-second columns use the canonical panel. Relational accuracy uses all 600 questions.

| System | Beat F50 | Downbeat F50 | Joint beat F50 | Joint downbeat F50 | Relational |
|---|---:|---:|---:|---:|---:|
| A_100_direct | -0.029 [-0.056, -0.005] | +0.003 [-0.019, +0.025] | -0.008 [-0.035, +0.015] | -0.026 [-0.057, +0.002] | +0.047 [+0.013, +0.081] |
| A_250_direct | -0.006 [-0.029, +0.016] | +0.000 [-0.021, +0.022] | -0.004 [-0.023, +0.017] | -0.024 [-0.051, +0.004] | +0.067 [+0.037, +0.098] |
| B_200_direct | -0.005 [-0.028, +0.017] | -0.000 [-0.025, +0.023] | -0.010 [-0.032, +0.010] | -0.043 [-0.075, -0.011] | +0.037 [+0.001, +0.076] |
| B_200_structured_B | — | — | — | — | +0.027 [-0.018, +0.072] |
| B_250_direct | -0.003 [-0.027, +0.018] | +0.004 [-0.021, +0.030] | -0.002 [-0.025, +0.021] | -0.029 [-0.064, +0.004] | +0.042 [+0.007, +0.076] |
| B_250_structured_B | — | — | — | — | +0.024 [-0.022, +0.077] |
| C_150_direct | -0.003 [-0.027, +0.019] | +0.008 [-0.016, +0.034] | -0.004 [-0.027, +0.017] | -0.020 [-0.048, +0.008] | +0.035 [+0.003, +0.071] |
| C_150_structured_C | — | — | — | — | +0.071 [+0.037, +0.105] |
| C_250_direct | -0.006 [-0.031, +0.017] | +0.018 [-0.005, +0.044] | -0.015 [-0.043, +0.011] | -0.007 [-0.038, +0.021] | +0.030 [-0.003, +0.066] |
| C_250_structured_C | — | — | — | — | +0.072 [+0.039, +0.107] |

## Gradient alignment

Mean cosine and number of negatively aligned matched crops. All adapter components are combined here. Per-component norms, dots, clipping and pairs are in the raw JSONL. Each crop is one recording.

| Checkpoint | Joint/direct | Joint/intermediate | Joint/answer | Joint/combined | Intermediate/answer |
|---|---:|---:|---:|---:|---:|
| O2 | +0.038 (1/4) | -0.040 (3/4) | -0.015 (3/4) | -0.009 (3/4) | +0.161 (1/4) |
| A:50 | +0.028 (1/4) | +0.021 (2/4) | -0.009 (1/4) | +0.021 (1/4) | +0.237 (0/4) |
| A:250 | +0.072 (0/4) | -0.014 (1/4) | +0.005 (2/4) | +0.025 (1/4) | +0.235 (1/4) |
| B:50 | +0.028 (1/4) | +0.083 (0/4) | -0.028 (4/4) | +0.062 (1/4) | +0.171 (0/4) |
| B:250 | +0.063 (1/4) | +0.161 (0/4) | -0.012 (3/4) | +0.154 (0/4) | +0.218 (0/4) |
| C:50 | -0.005 (2/4) | +0.042 (1/4) | +0.006 (2/4) | +0.011 (1/4) | +0.235 (1/4) |
| C:250 | +0.093 (1/4) | +0.050 (1/4) | -0.012 (2/4) | +0.006 (1/4) | +0.214 (1/4) |

## Temporary functional interventions

Values are mean held-out loss changes from the no-update control. Negative is better. SGD is unpreconditioned; AdamW uses identical fresh zero moments and weight decay 0.01. The raw file includes clipped and unclipped variants. The paired recording-bootstrap intervals are in `diagnostic_summary.json`. The diagnostic uses deterministic adapter evaluation mode, so dropout and historical accumulated optimizer moments are not reproduced.

| Checkpoint | Update | Direction | Joint | Direct | Intermediate | Answer | Restored |
|---|---|---|---:|---:|---:|---:|---|
| O2 | joint_list | sgd | 0.0011 | -0.0335 | 0.0041 | 0.0022 | True |
| O2 | joint_list | adamw | -0.0090 | -0.0152 | 0.0089 | 0.0004 | True |
| O2 | direct | sgd | 0.0006 | 0.0159 | 0.0015 | -0.0003 | True |
| O2 | direct | adamw | -0.0014 | -0.0903 | 0.0037 | -0.0102 | True |
| O2 | intermediate | sgd | -0.0002 | -0.0223 | 0.0004 | -0.0072 | True |
| O2 | intermediate | adamw | 0.0006 | -0.0783 | -0.0202 | -0.0003 | True |
| O2 | answer | sgd | -0.0004 | -0.0392 | -0.0014 | 0.0002 | True |
| O2 | answer | adamw | -0.0010 | -0.1146 | -0.0001 | -0.0304 | True |
| O2 | combined | sgd | -0.0002 | -0.0375 | 0.0027 | 0.0014 | True |
| O2 | combined | adamw | 0.0010 | -0.1013 | -0.0160 | -0.0207 | True |
| B:250 | joint_list | sgd | 0.0006 | 0.0253 | -0.0011 | -0.0027 | True |
| B:250 | joint_list | adamw | -0.0075 | -0.0234 | -0.0009 | -0.0039 | True |
| B:250 | direct | sgd | 0.0010 | 0.0341 | -0.0002 | 0.0032 | True |
| B:250 | direct | adamw | -0.0002 | -0.0677 | -0.0006 | -0.0035 | True |
| B:250 | intermediate | sgd | 0.0009 | 0.0499 | 0.0006 | -0.0003 | True |
| B:250 | intermediate | adamw | -0.0010 | 0.0129 | -0.0004 | -0.0025 | True |
| B:250 | answer | sgd | 0.0014 | 0.0350 | -0.0005 | -0.0003 | True |
| B:250 | answer | adamw | -0.0008 | -0.0466 | 0.0022 | -0.0070 | True |
| B:250 | combined | sgd | 0.0002 | 0.0147 | 0.0012 | 0.0017 | True |
| B:250 | combined | adamw | -0.0004 | -0.0194 | 0.0009 | -0.0039 | True |
| C:250 | joint_list | sgd | -0.0000 | -0.0235 | -0.0015 | 0.0004 | True |
| C:250 | joint_list | adamw | -0.0065 | -0.0643 | -0.0037 | -0.0002 | True |
| C:250 | direct | sgd | -0.0003 | -0.0661 | -0.0038 | 0.0003 | True |
| C:250 | direct | adamw | -0.0018 | -0.1220 | -0.0068 | -0.0008 | True |
| C:250 | intermediate | sgd | -0.0002 | -0.0245 | -0.0004 | 0.0000 | True |
| C:250 | intermediate | adamw | -0.0043 | 0.0223 | -0.0117 | -0.0003 | True |
| C:250 | answer | sgd | 0.0004 | -0.0370 | -0.0026 | -0.0002 | True |
| C:250 | answer | adamw | 0.0017 | -0.0133 | 0.0013 | -0.0007 | True |
| C:250 | combined | sgd | -0.0002 | -0.0398 | -0.0004 | -0.0003 | True |
| C:250 | combined | adamw | -0.0022 | -0.0269 | -0.0090 | -0.0008 | True |

## Intermediate evidence interventions

Continuous musical input is retained. Oracle and altered prefixes are diagnostic. Scores below are strict completed-answer accuracy.

| Checkpoint/condition | N | Accuracy | Correct intermediates | List F1 |
|---|---:|---:|---:|---:|
| O2|direct | 20 | 40.00% | None | — |
| O2|structured_free | 20 | 45.00% | 4 | — |
| O2|oracle | 20 | 35.00% | None | — |
| O2|altered | 20 | 5.00% | None | — |
| B:250|direct | 20 | 40.00% | None | — |
| B:250|structured_free | 20 | 45.00% | 7 | 0.5259 |
| B:250|oracle | 20 | 70.00% | None | — |
| B:250|altered | 20 | 0.00% | None | — |
| C:250|direct | 20 | 45.00% | None | — |
| C:250|structured_free | 20 | 60.00% | 9 | — |
| C:250|oracle | 20 | 75.00% | None | — |
| C:250|altered | 20 | 0.00% | None | — |

Teacher-forced development losses

* O2: intermediate 0.3068, answer 0.1775, n=20.
* B:250: intermediate 0.1632, answer 0.0134, n=20.
* C:250: intermediate 0.1954, answer 0.0150, n=20.

## Autoregressive prefixes

The two fixed recordings cover 5 and 30 seconds. Only newly generated events after the cut are scored. Paired F50 differences versus the correct prefix and recovery metrics are in `causal_summary.json`. The small sample makes intervals descriptive.

## Representation preservation

Historical frame-aligned PCA-64 linear-probe methodology, with balanced ridge fitting on matched training crops. Fixed O2 probes and independently refitted probes are both evaluated. AP is frame-level with ±1-frame labels. Geometry is measured on sampled frames.

| Checkpoint | Representation | Beat AP refit | Beat AP fixed | Downbeat AP refit | Rank |
|---|---|---:|---:|---:|---:|
| O2 | R4 | 0.4855 | 0.4855 | 0.2158 | 8.9881 |
| O2 | R7 | 0.4548 | 0.4548 | 0.2752 | 15.3720 |
| O2 | R9 | 0.5081 | 0.5081 | 0.3769 | 48.8792 |
| A:250 | R4 | 0.4862 | 0.4939 | 0.2203 | 8.8846 |
| A:250 | R7 | 0.4811 | 0.4688 | 0.2651 | 14.9836 |
| A:250 | R9 | 0.4905 | 0.4718 | 0.3455 | 47.6113 |
| B:250 | R4 | 0.4911 | 0.4909 | 0.2130 | 8.7982 |
| B:250 | R7 | 0.4765 | 0.4742 | 0.2914 | 14.7863 |
| B:250 | R9 | 0.4588 | 0.4576 | 0.3821 | 49.3150 |
| C:250 | R4 | 0.4870 | 0.4933 | 0.2099 | 8.7671 |
| C:250 | R7 | 0.4842 | 0.4595 | 0.3264 | 14.9985 |
| C:250 | R9 | 0.4676 | 0.4584 | 0.3505 | 48.1540 |
| A:100 | R4 | 0.4858 | 0.4913 | 0.2192 | 8.6349 |
| A:100 | R7 | 0.4568 | 0.4691 | 0.2750 | 14.5990 |
| A:100 | R9 | 0.4917 | 0.4838 | 0.3772 | 47.5038 |
| B:200 | R4 | 0.4919 | 0.4912 | 0.2130 | 8.7911 |
| B:200 | R7 | 0.4715 | 0.4757 | 0.3028 | 14.8430 |
| B:200 | R9 | 0.4597 | 0.4608 | 0.3932 | 49.4818 |
| C:150 | R4 | 0.4901 | 0.4921 | 0.2124 | 8.7143 |
| C:150 | R7 | 0.4617 | 0.4598 | 0.3298 | 15.0924 |
| C:150 | R9 | 0.4824 | 0.4611 | 0.3582 | 48.5162 |

Stream ablation, donor, shuffle and time-only probe results are in `representation_results.jsonl`. The same controls on generated joint events and direct QA are in `representation_behavior.jsonl`. Linear-probe changes alone do not establish information loss.

## Paired structured-answer contrasts

Differences are recording-macro accuracy changes against direct QA at the same checkpoint. Intervals use paired recording resampling over the full 600 questions.

| Contrast | Difference | 95% CI |
|---|---:|---:|
| B_200_structured_B minus B_200_direct | -0.011 | [-0.063, +0.041] |
| B_250_structured_B minus B_250_direct | -0.018 | [-0.074, +0.038] |
| C_250_structured_C minus C_250_direct | +0.042 | [+0.000, +0.080] |
| C_150_structured_C minus C_150_direct | +0.036 | [-0.004, +0.072] |

## Temporary-update free generation

The same local perturbations were evaluated on two held-out recordings. Values are changes from the matched no-update control. These estimates are descriptive. Full paired readouts are in additional_summary.json.

| Checkpoint | Update | Direction | Joint beat F50 | Joint downbeat F50 | Direct QA |
|---|---|---|---:|---:|---:|

### Prefix intervention readout

Joint beat F50 on newly generated suffixes, averaged over the three cut positions. Each duration represents one recording.

| Checkpoint | Seconds | Ordinary | Correct | Omit | Insert | Displace |
|---|---:|---:|---:|---:|---:|---:|
| O2 | 5 | 0.1257 | 0.1215 | 0.5940 | 0.2933 | 0.2927 |
| O2 | 30 | 0.3917 | 0.9781 | 0.9727 | 0.9781 | 0.9694 |
| B:250 | 5 | 0.6654 | 0.7667 | 0.7407 | 0.2357 | 0.2988 |
| B:250 | 30 | 0.0000 | 0.9781 | 0.9781 | 0.9781 | 0.9694 |
| C:250 | 5 | 0.1190 | 0.7368 | 0.7407 | 0.2035 | 0.2240 |
| C:250 | 30 | 0.9727 | 0.9727 | 0.9727 | 0.9781 | 0.9727 |

## Tempo, meter and consistency

| System | Tempo | Beats per bar | Beat consistency | Downbeat consistency |
|---|---:|---:|---:|---:|
| A_100_direct | 16.76% | 10.00% | 70.27% | 57.35% |
| A_250_direct | 18.53% | 14.85% | 77.96% | 62.67% |
| B_200_direct | 10.59% | 8.48% | 83.34% | 66.33% |
| B_250_direct | 10.59% | 8.48% | 83.53% | 65.08% |
| C_150_direct | 15.88% | 13.33% | 85.86% | 70.26% |
| C_250_direct | 13.53% | 12.12% | 84.24% | 67.85% |
| O2_direct | 20.88% | 17.58% | 84.59% | 70.08% |

The consistency columns compare standalone and joint outputs on matched crops across the available duration panels. Tracking error decompositions by position are in tracking_error_rows.jsonl and additional_summary.json.

## Reproduction and limitations

See `research/retrieval-optimization-interference-audit/README.md` for commands, fixed budgets and data provenance. Metrics are development-only. Recording-clustered intervals use 2,000 resamples with fixed seeds. Raw predictions, candidate-independent annotation audits, gradient matrices and interventions are retained alongside the summaries. No new persistent training was performed.
