# BeatLLM — Comprehensive final research and reproducibility report

**Report date:** 2026-12-05  
**Research status:** Exploratory model development closed; final characterization and release verification complete.  
**Scope:** Authorized development data only. Independent and confirmation data were not evaluated. GTZAN was not evaluated.

This document consolidates the scientific evidence, model-selection decision, resource recovery, implementation verification, and remaining publication blockers. Exact raw outputs, manifests, checkpoints, and detailed per-task analyses remain in the preserved research archive and the publication worktree; selected locations and identities are listed below. This report is intended to be copied as a single file.

## Executive summary

The selected unified candidate remains **S1 step 6,000**, with checkpoint SHA-256 `56eede4d576e82fd23928a604c3eb9f1553d0b0742e7d21b79cac9d65d8b78b2`. It is a parameter-efficient adapter trained with ordinary autoregressive cross-entropy between frozen Explore This features and frozen Qwen3.5-9B. The corrected representation uses explicit crop-relative timestamp anchors. The candidate was not changed during finalization.

The clean publication implementation reproduced the historical S1 output **byte for byte** on all 829 frozen development rows using the same cached features, Qwen snapshot, checkpoint, and decoding settings. One-crop tensor/token parity and one ordinary-CE update comparison also passed. No model weights or checkpoint artifacts were changed.

Evidence supports a limited, defensible method claim: frozen audio features can be aligned with a frozen language model through a small adapter and meaningful explicit time anchors, and the resulting model can perform both event generation and diverse rhythmic instruction tasks. The evidence does **not** support tracking superiority over the recovered conventional CNN, broad unseen-task transfer, a universal reasoning advantage, longer-context robustness, or independent generalization.

The principal remaining bottlenecks are data/provenance and publication metadata, not a need for another optimization phase:

1. Historical reports identify the official Explore This fold-0 checkpoint used for S1 caches (`fa537309…2e2a9bc`); the separately trained local reproduction was the wrong comparison. Fresh official features closely match the historical cache, and same-crop S1 inference shows only small numerical sensitivity. The 10/20/30-second evaluation remains unrun.
2. No eligible independent evaluation set was established. Candidate Explore This corpora have upstream validation exposure and unresolved disjointness, permissions, selection history, and annotation-quality questions.
3. The DeSTA V2 initialization weights and complete upstream training lineage are missing, preventing exact regeneration from an untrained adapter.
4. The publication tree has no top-level BeatLLM license; a project license must be chosen before public redistribution.

No training process remains active. No independent predictions were produced. No GitHub push occurred.

## 1. Frozen model, data scope, and protocol

### Candidate identities

| Role | Checkpoint | SHA-256 |
|---|---|---|
| Primary unified candidate | S1 step 6,000 | `56eede4d576e82fd23928a604c3eb9f1553d0b0742e7d21b79cac9d65d8b78b2` |
| Secondary relational/event reference | S1 step 2,000 | `f85cbf0da2a484b9723e0a89ec9c238b22b48226e2f33fbe2d117430a1d30dc8` |
| Secondary evidence-first reference | C2 step 6,500 | `b1ae556ab9f459113ca0274615c476d953ba4b3aa3d3d898963d13de5406f10b` |
| Shared earlier initialization reference | D_003 step 2,500 | `dc49f6e59dc414b78834a66f541b936f879667fe4c85cf4c0c46febd8b0eb79b` |

Frozen Qwen3.5-9B snapshot revision: `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Explore This and Qwen remain frozen. The final development manifest has 829 rows (170 event crops and 319 core QA rows; additional panels are reported separately), SHA-256 `cc239dd00464cf373d4751af705d05c3f078c00c9c1af2891ac5cbeb72b84667`.

The protocol was frozen before independent data access. Its hash is `e11665bae1650a75f60431da2c83baae2bad27f38fd8f129abf5b9ebb715e287`. Continuous-time event scoring uses one-to-one matching against original annotation timestamps at 20, 50, and 70 ms. Historical integer-frame results remain separate. Paired comparisons use recording-cluster bootstrap intervals; they are development estimates and do not correct for prior development-set reuse.

### Main common-panel continuous-time event scores

These are recording-macro event F1 scores on the common 170-crop panel, not historical integer-frame metrics.

| System | Beat F20/F50/F70 | Standalone downbeat F20/F50/F70 | Joint beat F20/F50/F70 | Joint downbeat F20/F50/F70 |
|---|---|---|---|---|
| S1-6000 | .6425/.7875/.8026 | .5749/.6942/.7100 | .6680/.8024/.8198 | .5829/.6720/.6964 |
| S1-2000 | .6009/.7717/.7958 | .5816/.7071/.7212 | .5868/.7689/.7929 | .4970/.6390/.6572 |
| C2-6500 | .6282/.7830/.8070 | .5985/.7166/.7292 | .6273/.7683/.7922 | .5424/.6423/.6671 |
| D_003-2500 | .4935/.7096/.7556 | .5029/.6723/.7013 | .4745/.7089/.7503 | .3873/.5543/.5750 |
| T0-1000 | .6248/.7721/.7977 | .3246/.4190/.4313 | .5993/.7413/.7628 | .1571/.1771/.1810 |
| T2-1000 | .5711/.7579/.7898 | .5608/.7033/.7224 | .5653/.7395/.7730 | .4736/.5789/.6066 |

S1-6000 improves joint beat F50 over S1-2000 by .034 (95% paired CI [.011, .057]); joint downbeat rises by .033 ([-.004, .069]). Overall-tempo QA also improves with continuation, described below. S1-2000 and S1-6000 retain different strengths; preserve both.

### Conventional CNN comparison

C_001 predictions were recovered from Fatcat and rescored from event timestamps against original annotations; checkpoint inference was not needed. Its update-500 CNN scored beat F20/F50/F70 `.7320/.8305/.8456` on the same 170 crops. Compared with S1-6000, C_001 is +.0430 F50 (95% paired CI [+.0141,+.0733]), +.0895 F20, and +.0430 F70. C_001 was selected on the same development panel, so this is descriptive and potentially optimistic. The conventional CNN is the strongest measured beat estimator in this common comparison. Do not claim BeatLLM tracking superiority.

## 2. Historical evidence reconciliation

### Representation and instruction learning

Early work tested synthetic numerical/timestamp representations, tiny-set reconstruction, and instruction-diverse supervision. The synthetic Stage1 instruction-diverse 30k run reached validation macro accuracies of 52.69% (direct) and 52.12% (balanced), with development 51.85% and 51.29%. Reconstruction-only validation was 16.94%/18.67%. This supports task diversity over reconstruction-only for those synthetic conditions; it does not establish broad audio generalization.

DeSTA V1/V2 and related semantic experiments connected actual Explore This features to varied rhythmic questions. V1 context controls scored 62.1% with correct context versus 49.4% constant context; V2 corrected feature derivations but showed a smaller overall correct-versus-constant gain (+3.38 percentage points, CI [.52, 6.23]). V1/V2 had useful task-specific results but class imbalance, output collapse, and derived-channel defects constrain claims. The held-out DeSTA V2 question-template family was not broad paraphrase or unseen-task transfer.

An earlier report claimed question-selected operand supervision improved counterfactual accuracy from about 22% to 86%. The required manifest, raw predictions, and exact operand construction could not be recovered. That value is **unverified**. Supplying oracle operands, selecting them externally, teaching a model to retrieve them, and supervising a model to generate them are distinct interventions.

### Explicit temporal anchors and grounding

The corrected `v2_crop_relative` coordinates provide meaningful frame-aligned timestamp anchors. In A_008, meaningful anchors substantially outperformed neutral timestamp fillers and removing anchors: event F50 on beat list was .545/.249/.227, downbeat list .450/.081/.065, joint beat .480/.215/.202, and joint downbeat .112/.012/.031 for meaningful/no-anchor/neutral, respectively. The paired meaningful-minus-neutral gains were +.318 beat-list, +.386 downbeat-list, +.279 joint beat, and +.081 joint downbeat; the last gain is smaller but positive under that pilot. The experiment used one seed and 500 updates; report it as a controlled development result, not independent validation.

D_003 actual-audio versus time-only controls show the model depends on musical input. At F50, actual versus time-only differences were +.328 beat list, +.507 downbeat list, +.401 joint beat, +.473 joint downbeat, +.359 beats per bar, and +.209 tempo, with paired intervals excluding zero for those listed comparisons. Donor-input controls also shifted outputs toward donor-derived answers, supporting input grounding while not proving a single causal mechanism or broad generalization. Hidden-state probes show rhythmic information is accessible to simple readouts; a probe is not evidence of reliable free-generation retrieval.

### B_002 and initialization

B_002 was completed and not rerun. Under its matched beat-list-only 1,000-update schedule, random initialization scored macro F50 .689 and DeSTA initialization .568; difference DeSTA-minus-random −.121 (95% paired CI [−.177, −.065]). This is a one-seed, finite-budget result for that training condition, not a general initialization claim.

### Cross-LLM and relational evidence

The historical D_001 result is verifiable but narrow: frozen Qwen3.5-9B scored 50% and the 27B snapshot 89.5% on a supplied-boundary same-bar phase task, with greedy no-thinking generation and a 128-token limit. This does not show that 27B is superior on other operations or audio alignment.

Expanded relational training is not automatically beneficial. B1 used 2,000 updates from the shared D_003 initialization with 600 explicit beat/downbeat/joint event rows (30% of updates), 1,000 relational rows (50%), and 400 original tempo/bar QA rows (20%). The mixture included event selection/counting, metrical phase, same-bar membership, tempo comparisons/trends, compositions, and counterfactual pairs. B1 reached exact relational task macro .329 versus S1 .349; event-list exposure alone did not solve tracking trade-offs. Held-out paraphrase accuracy was .462 for B1 versus .500 S1, and all four compared models achieved only 2/39 exact hits on the held-out composition task. These panels do not demonstrate unseen-task transfer.

## 3. Frozen-Qwen reasoning ceiling and direct continuous estimation

On common rhythmic questions, frozen Qwen3.5-9B task-macro accuracy was .506 with full oracle event lists, .580 with question-selected oracle operands, and .605 when the operation was explicitly stated. Operand selection can perform part of the task in advance—for example, selecting events inside an interval exposes interval membership; supplying bounding downbeats simplifies bar membership. Those comparisons test symbolic computation given selected evidence, not musical retrieval. Qwen passed an answer-expression control on 63/63 examples, so the main oracle failures were not formatting failures. Numerical tempo and beats-per-bar computation remained weak even with correct events.

Direct continuous-input S1-6000 predicted overall tempo correctly on 50/163 questions (.307), up from S1-2000 at 31/163 (.190); paired gain +.117 [+.049, +.184]. By comparison, Qwen from oracle event text scored .055 and Qwen on textual ET/CNN/S1 events scored .025–.043. Deterministic calculation from decoded events was stronger: Explore This threshold .583, Viterbi .564, CNN .503, S1 events .485. For beats per complete bar, direct S1 was .500, Qwen on oracle event text .359, Explore This threshold .603, and Viterbi .641. Continuous direct estimation is complementary to weak LLM arithmetic; deterministic event pipelines remain stronger on these measures. Do not force every rhythmic task through generated discrete event lists.

For the same S1 relational responses, normalized strict full-string scoring gives 412/1,178 (task macro .349). Task-aware recoverable scoring, which accepts numeric/time tolerances and compound answers, gives 487/1,178 (task macro .412). Predictions are identical; this is a metric-definition change, concentrated in count, first/last, nearest, and local-tempo answers. Label the metrics clearly; do not present the difference as a model improvement.

For the 39-example composition panel, regenerated S1-2000 scores 2/39 under exact timestamp equality and 6/39 at ±50 ms with correct label. The historical raw rows were not retained, so identity with the earlier predictions cannot be verified. S1-6000 scores 9/39 at ±50 ms; its paired interval versus S1-2000 includes zero. The panel is too small for broad compositional-generalization claims.

## 4. Matched ordinary-CE and auxiliary-objective findings

### S1 ordinary-CE scaling

S1 was continued for a fixed 4,000 additional updates from step 2,000, restoring adapter and AdamW state and starting a new 4,000-update cosine schedule. The sampler and RNG were fresh, and the fixed schedule replayed from manifest row zero. This is verified from the historical config, trainer source, and checkpoint counters. The actual 4,000-row manifest used no preference or diffusion loss. It contains 20 concrete task labels: 1,200 event-list rows, 800 direct overall-tempo/bar answers, and 2,000 relational/rhythmic QA rows across 15 labels. The exact label counts and manifest hash are in the current publication handover; “five-task relational recipe” was an inaccurate summary. The fixed schedule had 1,000 rows each from ASAP, Ballroom, Candombe, and GuitarSet; across the run 1,202 recordings and 2,993 crops were seen. Of 4,000 presentations, 1,993 crops were new relative to the initial S1 phase and 1,007 were repeats. Runtime was 17,081 seconds on A6000 (0.351 updates/s), peak allocated/reserved memory 20.49/41.61 GiB.

Continuation improves some outcomes and not others: joint beat F50 rose .034 with paired CI [.011,.057], joint downbeat +.033 with CI [−.004,.069], overall-tempo QA improved from 31/163 (.190) to 50/163 (.307) with CI [.049,.184], while beats-per-bar QA remained .500. This is evidence for useful but mixed CE scaling through 6,000 updates, not an unlimited continuation justification. No further CE continuation is recommended before independent evaluation.

### Event preference E0–E3

The existing E0/E1 raw outputs were analyzed and matched E2/E3 arms were completed at 500 updates. E2 used λ=.3; E3 λ=1.0. All arms used the same initialization, seed, training rows, optimizer/schedule, decoding, and full panel.

| Arm | Beat-list F50 | Downbeat-list F50 | Joint-beat F50 | Joint-downbeat F50 | Tempo QA | Beats/bar QA |
|---|---:|---:|---:|---:|---:|---:|
| E0 CE | .754 | .704 | .764 | .619 | .209 | .519 |
| E1 λ=.1 | .766 | .699 | .772 | .640 | .227 | .545 |
| E2 λ=.3 | .758 | .695 | .772 | .633 | .239 | .519 |
| E3 λ=1 | .762 | .701 | .776 | .629 | .166 | .532 |

E1−E0 paired 95% intervals included zero on all four event tasks. E2/E3 were not monotonic; E3 had the weakest tempo QA. E1 produced small mixed changes in omissions, additions, and timing; exact standalone-to-joint agreement rose modestly, while independently generated downbeat-to-beat compatibility remained about .26. All E0/E1 event outputs were valid and terminated; beats/bar QA had eight truncations in each. No coefficient produced convincing overall event or consistency gains.

The original eight-row calibration selected λ=.1 despite a median preference/CE gradient norm ratio .07494 and p90 .26746; after weighting, median was only about .00749. A broader 24-pair/24-CE-example diagnostic measured median raw ratio .0420, p90 .3260, range .0025–.5918; cosine alignment median +.189, range −.414 to +.734. At λ=1, the median/p90 ratios are .042/.326; the weak result cannot be repaired by an unbounded coefficient search. Close this objective.

### Genuine masked diffusion M0/M1/M2-new

The earlier M2 feasibility pilot was fixed-rate categorical reconstruction, not diffusion. Its background argmax was misleading in an eight-crop pilot with 95.35% background labels; a later in-sample probability analysis showed thresholded peaks but did not establish held-out performance. The later bounded M2-new experiment was genuine conditional masked denoising: separate binary beat/downbeat channels, absorbing MASK corruption with independently sampled rates Uniform[.05,1], 40% fully masked sequences, musical frame conditioning, positive-balanced masked-position BCE, sampled mask/timestep conditioning, and a two-channel auxiliary head. The MDM gradient passed through frozen Qwen hidden states to the adapter; answer labels were loss-only, not musical conditioning. Full-mask and full one-second interval masks and time-only/donor controls were tested. It was not required at inference.

M0 was CE-only, M1 used a matched fixed 50% mask reconstruction head, and M2-new used the genuine diffusion objective. They shared D_003 initialization, first 500 training rows, seed and schedule, and full 829-row development evaluation. M1 and M2 used matched auxiliary-head capacity. M0 was reused from the exact CE-only first 500 updates.

| Event metric | M0 | M1 | M2-new | M2-new minus M0, paired 95% CI |
|---|---:|---:|---:|---:|
| Beat F20 | .620 | .620 | .592 | −.027 [−.057,.006] |
| Beat F50 | .730 | .717 | .700 | −.030 [−.063,.002] |
| Beat F70 | .775 | .756 | .736 | −.039 [−.067,−.013] |
| Downbeat F20 | .530 | .559 | .493 | −.037 [−.077,−.002] |
| Downbeat F50 | .600 | .619 | .560 | −.040 [−.076,−.004] |
| Downbeat F70 | .625 | .637 | .577 | −.048 [−.087,−.012] |

M2 harm concentrates in joint output: joint beat F50 falls .070 and joint downbeat .081 versus M0. Event count errors and missing/additional events increased, strict validity dropped .998→.978, downbeat/beat cross-question agreement declined, and independently generated downbeats aligned with independently generated beats in only .153 of recordings (M0 .200, M1 .294). Auxiliary-only diffusion decoding did not rescue the result: downbeat F50 .349 with recall .904, precision .216, and 1,955 predicted downbeats for 468 references. The ordinary autoregressive outcome is decisive: do not include or extend this MDM implementation.

M1 showed a small downbeat trade-off and slightly worse beat completeness, with no convincing generation gain. M2 gradient scale calibration was substantial (median MDM/CE norm .167, p90 .792; λ=1) and actual musical conditioning outperformed time-only on a tiny training-only six-crop diagnostic, but that feasibility check did not translate into ordinary AR gains. This rejects the tested objective/configuration; it is not evidence that every possible denoising method is ineffective.

### Balanced relational mixture B1

B1’s 2,000-update learning curve was non-monotonic: equal-task F50 .650 at 0, .695 at 250, .673 at 500 on the full 829-row panel, then noisy 100-row diagnostics .732 at 750, .782 at 1,000, .743 at 1,250, .757 at 1,500, .733 at 1,750; terminal full panel .715 at 2,000. Do not compare the smaller diagnostic points as if they shared the full panel.

At 2,000 updates B1 exact relational task macro was .329 versus S1 .349, S0 .253, and S2 .263. B1 did not outperform the strongest S1. Event F50 standalone beat/downbeat was .770/.699; joint beat/downbeat .756/.591, versus S1 .772/.707 and .769/.639. B1’s joint-downbeat F50 was lower than S1 by .048 (95% paired CI [−.092,−.004]). Held-out paraphrases were .462 B1 vs .500 S1; the 39-example composed task was 2/39 for all B1/S0/S1/S2. Its 600 event rows at 2,000 updates match S2’s event exposure at 1,000 updates, not total update budget. B1 is a tested mixture, not the final candidate.

## 5. Evidence-first supervision and interface findings

C0/C1/C2 each continued from S1 step 6,000 for 500 updates, restoring optimizer state and using common training recordings/event replay. C0 trained direct answers; C1 trained separate evidence and direct-answer tasks; C2 trained evidence followed by answers while retaining direct-answer tasks. Frozen Qwen and Explore This remained unchanged.

Answer target tokens including EOS were 14,922 (C0), 18,568 (C1), and 19,506 (C2). C1 had 24.4% more than C0; C2 had 30.7% more than C0 and 5.0% more than C1. Operand example counts for C1/C2 matched, but target token/loss exposure did not; the C2 gain cannot be attributed solely to evidence-first ordering.

| System | Relational task macro | Held-out paraphrase macro | Composition within 50 ms |
|---|---:|---:|---:|
| S1-6000 | .389 | .550 | 9/39 |
| C0 | .403 | .550 | 8/39 |
| C1 | .401 | .546 | 9/39 |
| C2 | .428 | .559 | 8/39 |

C2 exceeded S1 relational macro by +.039 [+.021,+.057], and C0/C1 by +.025/+ .027 on the same panel, but C2 did not improve composition. Task gains were mixed: beats-between-downbeats +.138, first-after +.050, local tempo +.075 and same-bar +.075; compare-tempo −.034 and tempo-trend −.037.

Evidence retrieval was poor. Neither C1 nor C2 produced an exact reference operand array. Event F1 for C1/C2 was .061/.076 on first-after and .103/.084 on compare-tempo. Evidence-first C2 terminated on only 60.8%/63.8% of rows for those tasks (39.2%/36.2% truncated); valid JSON often contained unusable ranges or unrequested dictionaries. C2 direct first-after accuracy on the same evidence panel was 79.2%, versus 38.3% when forced through the evidence-first prompt. On 66 computationally usable first-after rows, direct C2 got 54/66, evidence-derived deterministic answer 45/66, and generated evidence-plus-answer 43/66; this is a selective subset, and C2 had no exact evidence matches.

Small evidence-prefix interventions (16 prompts per task, one duplicate) found first-after accuracy 10/16 with oracle evidence, 5/16 with altered evidence, 9/16 direct; compare-tempo 3/16, 2/16, 5/16. Changed evidence changed continuation in 60%/33% respectively, but did not make computation reliable. Evidence-first supervision therefore does not warrant extension as configured. The error decomposition distinguishes evidence retrieval errors, termination/exposure bias, and weak arithmetic; the observations do not support a single universal bottleneck.

Question-first musical-token ordering was not trained or evaluated in this round. It remains a plausible bounded diagnostic, not a required next experiment or a candidate-model prerequisite. Factorized beat-time plus downbeat-index generation was not developed into an audio-conditioned training arm; there is no evidence here to include it. Do not describe paraphrase performance as unseen-task transfer.

## 6. Feature-stream and textual-interface controls

### Transformer, Grid, Subgrid inference sensitivity

The S1-6000 checkpoint was evaluated after zeroing one cached stream while retaining its timestamps, token slots, masks, and stream identity. This is **inference-time sensitivity**, not matched architectural ablation.

| Condition | Beat list F50 | Downbeat list F50 | Joint beat F50 | Joint downbeat F50 | Beats/bar QA | Tempo QA |
|---|---:|---:|---:|---:|---:|---:|
| Full S1 | .788 | .694 | .802 | .672 | .500 | .307 |
| Zero Transformer values | .365 | .589 | .250 | .195 | .308 recoverable (.179 exact) | .049 |
| Zero Grid values | .776 | .701 | .807 | .685 | .513 | .307 |
| Zero Subgrid values | .727 | .418 | .761 | .216 | .308 | .227 |

Paired joint beat/downbeat F50 changes were −.552/−.477 for Transformer, +.005/+ .013 for Grid, and −.042/−.456 for Subgrid. Transformer and Subgrid have clear sensitivity in this interface. Grid-value zeroing showed little change; Grid timestamp coordinates and token slots remained, so **this does not show Grid is unnecessary**. No matched stream-removal training was done; do not make causal architectural claims.

### C_002 posterior-text baseline

C_002 compared frozen Qwen on a 280-state Subgrid posterior table, hard decoded event text, or no event evidence, on the same 170 crops × three event-list questions. Qwen used BF16, greedy/no-thinking decoding, 256-token budget. Deterministic threshold, Viterbi, and posterior argmax were also evaluated.

| Condition | Beat-list F50 | Downbeat-list F50 | Joint beat F50 | Joint downbeat F50 |
|---|---:|---:|---:|---:|
| S1-6000 direct | .788 | .694 | .802 | .672 |
| Qwen with threshold-event text | .799 | .668 | .799 | .668 |
| Qwen with soft posterior table | .648 | .674 | .542 | .580 |
| Qwen question only | .000 | .012 | .000 | .012 |
| Deterministic threshold | .799 | .668 | .799 | .668 |
| Deterministic Viterbi | .807 | .690 | .807 | .690 |
| Deterministic posterior argmax | .787 | .690 | .787 | .690 |

Hard-event text reproduced threshold-decoder outputs on all 510 rows under recoverable parsing; its paired F50 differences versus S1 were small and uncertain. Qwen’s posterior-table output was weaker than deterministic decoding of those same posterior rows. Qwen terminated on all rows, so truncation was not the cause. Posterior-table mean input/output was 508/28.7 tokens, hard-event text 145/47.2, question-only 68/2.0; latency summed 555/803/43 seconds. This demonstrates interface/format sensitivity; it does **not** demonstrate that continuous features contain more musical information.

## 7. Resource recovery, independent-set audit, and longer contexts

### Recovered archives and annotations

Full-recording Beat This spectrogram bundles were found on external storage, including ASAP, Ballroom, Candombe, GuitarSet, and other corpora. They are stored as `[frames,128]` mel spectrograms at 50 frames/s, computed from mono 22,050-Hz audio with 1,024-point FFT, hop 441, Slaney mel bands 30–11,000 Hz, and `log1p(1000*x)` scaling. Original waveform audio was not recovered. The spectrogram record is [Beat This on Zenodo](https://zenodo.org/records/13922116), licensed CC BY 4.0; attribute it when using those features. The pinned annotation source is `external/beat-this-annotations`, commit `fd9fcc0896cb78730bae735102c8753ef3a3badd`.

For a checked ASAP development crop `Bach_Fugue_bwv_862_Song04M`, frame 6,865 (137.3 s), duration 5.0 s, the annotation file `asap/annotations/beats/Bach_Fugue_bwv_862_Song04M.beats` has SHA-256 `c33222f47c61efceee823c2cff735a9792836605973714c89dc96e1aa1dfa366`. The full track `(7786,128)` and its exact `(250,128)` crop were read from archives on disk4 and disk1; the duplicate crops matched exactly.

### Explore This checkpoint identity and fresh-feature S1 evaluation

The apparent cache mismatch came from comparing the historical cache with the wrong local checkpoint. The November 26–29 reports cite official fold-0 SHA-256 `fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc`. The author-released fold-0 checkpoint was recovered from the official share linked by the upstream Explore This README pinned at commit `066c36ea8c82661b77938ee88e3e0a10070ce494`, and hashes to this exact value. The upstream repository and weights are MIT-licensed. The independently trained local reproduction is a different file: SHA-256 `33d25dfa21b1ff7ae679d7d51d73f6b161be4cddc4ccd6fafaa638812e4fe833` (78,039,878 bytes versus 78,039,686 bytes for the official checkpoint). On the same checked crop, the old cache matches official Transformer/Grid features closely (MAE .000734/.000340, correlations 1.000/.9999999), while features from the local reproduction differ substantially (MAE 4.412/2.075; correlations .875/.544). The migration manifest’s official hash field has one extra trailing `7`; the direct checkpoint hash and contemporaneous report hash are 64-character `...2e2a9bc`.

To confirm this across the S1 panel, official V2 fold-0 features were freshly extracted for the same 170 development crops (829 task rows), reading the existing Beat This spectrogram archives and development manifest only. Existing development targets were used for scoring. No waveform audio was processed, and no spectrogram or annotation was regenerated; confirmation, GTZAN, and independent data were not accessed. The old caches contain 10 Subgrid rows, while the official extractor stores 250 framewise states with a validity mask. That mask selects the same 10 timestamps as the historical cache; all 510 stream time arrays match exactly. After casting fresh values to the historical fp16 storage dtype, elementwise MAE across the 170 crops is `4.03e-5` for Transformer, `7.36e-6` for Grid, and `3.27e-6` for selected Subgrid; respectively 93.40%, 97.999%, and 97.160% of elements are exactly equal. The residual numeric differences are small and consistent with feature-extraction/storage numerics, not different model weights.

The unchanged S1-6000 adapter (checkpoint SHA-256 `56eede4d576e82fd23928a604c3eb9f1553d0b0742e7d21b79cac9d65d8b78b2`) was then run on all 829 same-question rows with fresh official-checkpoint features. There was no retraining. The Qwen model, decode settings, task rows, and scorer matched the stored S1 validation run. The model input length stayed exactly at a mean 1,558.80 tokens, confirming the full-resolution Subgrid mask preserved the historical selected-token count. Raw responses were identical on 728/829 rows; validity, EOS, and truncation rates were identical.

| Outcome | Historical cache | Fresh official fold-0 | Difference (recording-paired 95% CI where shown) |
|---|---:|---:|---:|
| QA normalized exact-answer accuracy, 319 rows | .4013 | .3981 | −.0031 [−.0186, +.0095] |
| QA task macro | .4034 | .4002 | −.0032 |
| Overall tempo | .3067 | .3067 | .0000 [−.0184, +.0184] |
| Beats per complete bar | .5000 | .4936 | −.0064 [−.0256, +.0128] |
| Standalone beat F20/F50/F70 | .7192/.7860/.8023 | .7203/.7859/.8027 | F50 −.0001 [−.0022, +.0023] |
| Standalone downbeat F20/F50/F70 | .6535/.6950/.7108 | .6514/.6900/.7049 | F50 −.0050 [−.0110, −.0004] |
| Joint beat F20/F50/F70 | .7481/.8018/.8205 | .7474/.8005/.8212 | F50 −.0013 [−.0108, +.0084] |
| Joint downbeat F20/F50/F70 | .6347/.6728/.6972 | .6373/.6761/.7014 | F50 +.0033 [−.0071, +.0139] |

These are historical integer-frame event metrics (20/50/70-ms frame tolerances), not a new continuous-time evaluation. The only clear small change is a roughly half-point reduction in standalone downbeat F50/F70; joint downbeat generation slightly increases, and its paired interval includes zero. This does not support a material encoder-weight mismatch or a broad S1 performance change. Exact text differed on 101 rows despite very small feature differences, showing greedy generation sensitivity to numerical perturbations; task-level scores mostly remain stable. The checkpoint, feature-comparison, and prediction artifacts are preserved in the research archive and identified by hashes in the current publication handover; no machine-specific filesystem paths are required to identify them.

Feature extraction and temporal assembly were verified on 5-, 10-, 20-, and 30-second crops. S1 predictive quality for contexts longer than the fixed 5-second publication panel was not evaluated, so these implementation checks do not establish length generalization. The ongoing length-generalization study is separate from the frozen S1-6000 baseline.

### Independent evaluation eligibility

No predesignated independent or confirmation manifest was recovered. Official eight-fold assignments are available for HJDB, Hainsworth, Filosax, Groove MIDI, JAAH, Harmonix, and RWC. Explore This used fold 0 for validation and other folds for training. Fold-0 validation counts were HJDB 29/235, Hainsworth 28/222, Filosax 6/48, Groove MIDI 42/336, JAAH 15/113, Harmonix 114/911, RWC 29/226. Exact upstream checkpoint-selection exposure is unknown. These corpora are not currently eligible as independent evaluation for the full pipeline, even where they are outside S1 adapter training. Composition overlap, permissions, and annotation quality must also be resolved and eligibility frozen before prediction. No candidate-corpus predictions were generated.

GTZAN remains excluded. A broad filename-only external-drive search incidentally printed some GTZAN `.beats` paths and sizes. No GTZAN annotation contents, audio, features, labels, or predictions were opened or used, and no GTZAN evaluation occurred. This metadata-only incident is recorded in the resource audit; avoid broad searches traversing that directory.

## 8. Training lineage and compute

The verified forward lineage is DeSTA V2 initialization → D_003-2500 → S1-2000 → S1-6000. D_003 used DeSTA V2 weights only and ran 2,500 ordinary-CE updates on five tasks (seed 291129, batch 1, LR 2e−5, 75 warmup steps/cosine); it did not restore optimizer/scheduler/sampler/RNG. S1-2000 initialized from D_003 weights only, with fresh optimizer and fixed 2,000-row schedule. S1-6000 resumed S1-2000 adapter and optimizer state, with a fresh 4,000-update schedule; sampler and RNG were fresh, and the fixed manifest restarted at row zero.

The DeSTA V2 source checkpoint is referenced by SHA-256 `7892d4bdbebce66e449e27b884b16598e79b14e5018775e6870f3436c88f41a3`, but the weights and complete upstream presentation/scheduler history were not recovered in the preserved S3 store or searched Fatcat/external workspaces. Thus S1 is traceable from D_003 forward, but exact regeneration from a random/untrained adapter is blocked.

The adapter has 3,139,066 trainable parameters. A one-step historical-vs-release ordinary-CE comparison used a training-only row: teacher-forced logits were bitwise equal; masked loss and manual recomputation were both 1.0732022524; Qwen gradients were zero and all adapter gradient entries were nonzero. AdamW performed one update. Gradient correlation was .999885 and update correlation .990875, with small differences consistent with CUDA reduction nondeterminism. No checkpoint was saved.

## 9. Publication implementation, parity, and repository status

The compact Python package contains 2,629 lines under `beatllm/` and 872 lines under `scripts/`. Main responsibilities are Explore This loading/stream decoding, feature caches and manifests, temporal anchoring, the multistream adapter, frozen Qwen integration, ordinary CE training, instruction generation, inference, and standardized event/QA scoring. The complete source/API inventory is in this report’s companion [implementation audit](docs/IMPLEMENTATION_AUDIT_20261205.md).

Release changes add a weights-only `--init` trainer path, fixed manifest-order schedule support, and row/crop/task exposure logging; they do not run training. Explore This loading now preserves an explicitly selected upstream source root and uses strict checkpoint loading with constructor defaults when historical hyperparameters are absent. The validated environment was Python 3.11, PyTorch 2.5.1+cu121, Transformers 5.12.1, Accelerate 1.14.0, Tokenizers .22.2, Safetensors .8.0, NumPy 2.4.4, and PyYAML 6.0.3; the Qwen optional dependency pins match those tested library versions.

On one crop, raw feature values/times, adapter tensors, anchor coordinates/IDs, Qwen tokens/embeddings/attention, teacher-forced logits, generated IDs/text, EOS and truncation all matched between old and clean implementations. The full 829-row replay then matched the historical raw output byte for byte: both SHA-256 values are `84bb1b5343623cc538a6291a48db9cf4c8029a6d4542bae052e582deadb1e665`. All 829 IDs, token sequences, texts, EOS/truncation flags, and token counts match; summaries are identical after excluding only output-path metadata. On A6000, strict validity/EOS was 98.91%, truncation 1.09%, mean input 1,558.80 tokens and mean output 33.98 tokens. The full replay and comparison JSON are preserved under `results/parity/`.

The publication work is committed locally on `final/paper-release-20261205` at `9e9f6a1` (“Finalize BeatLLM publication artifacts”). There was no public push. The full research archive, checkpoints, raw outputs, and historical branches remain preserved separately. The release tree has no top-level LICENSE, and its submodule worktrees are not populated. Do not redistribute until the project license is chosen and exact upstream notices at pinned commits are reviewed. The Zenodo spectrogram bundle is CC BY 4.0; model/data terms remain source-specific.

## 10. Paper claims and final recommendations

### Appropriate main-paper claims

- A lightweight trainable adapter can align frozen Explore This musical representations with a completely frozen Qwen language model.
- Corrected crop-relative temporal coordinates and meaningful explicit anchors are important to the tested interface; the meaningful-versus-neutral anchor evidence belongs in the main results or a focused ablation section.
- S1 supports event generation and multiple rhythmic QA families on the authorized development distribution.
- Direct audio-conditioned answers and deterministic computations from decoded events have complementary strengths; performance depends on the operation.
- C_001 is stronger on development beat tracking under the common continuous-time comparison; this must be reported plainly.
- All reported model evidence is development-only. Independent generalization remains untested.

### Keep in supplement or historical analysis

Feature-zeroing sensitivity (with Grid caveat), frozen-Qwen oracle/text controls, C_002 posterior serialization, C0/C1/C2 supervision, evidence-prefix interventions, B_002, event-preference calibration, MDM/M1 negative outcomes, historical integer-frame metrics, and metric-provenance reconciliation. Explain clearly which results are matched training comparisons, inference-time interventions, or oracle diagnostics.

### Do not claim

- BeatLLM outperforms conventional CNN beat tracking.
- The model has broad unseen-task or compositional generalization based on the small panels.
- Qwen reliably reasons numerically from event lists, or all errors share one cause.
- Grid is unnecessary based on value-zeroing.
- C2’s relational gain is solely due to evidence-first ordering; answer-token exposure differs.
- C_002 demonstrates continuous features contain more information than text.
- Longer-context performance or independent generalization has been established.
- A general random-versus-DeSTA initialization advantage from B_002.

### Final candidate decision

Retain S1-6000 as the primary development candidate because it has stronger joint-event generation than C2 and a useful direct overall-tempo gain over S1-2000. Retain S1-2000 as a relational/event reference and C2 as a secondary QA reference. Do not extend the current preference, diffusion, evidence-first, or arbitrary CE directions. No further model experiment is necessary before an independent evaluation, provided an eligible licensed split is found and frozen under the existing protocol.

## 11. Completion ledger and open items

| Item | Status | Conclusion |
|---|---|---|
| S1 candidate and checkpoint identity | Complete | S1-6000 retained; hash verified. |
| Common continuous-time scoring, C_001 rescore | Complete | CNN remains strongest measured beat system on this panel. |
| S1 same-question QA/text/deterministic baselines | Complete | Direct continuous QA complements, but does not replace, event-based deterministic computation. |
| E0–E3 preference objective | Complete | No convincing coefficient; closed. |
| M0/M1/M2-new structured supervision | Complete | Genuine MDM tested; ordinary AR outcome negative; closed. |
| B1 balanced relational mixture | Complete | Does not surpass S1; not selected. |
| C0/C1/C2 and evidence interventions | Complete | C2 relational gain is confounded by target exposure; retrieval/termination/computation remain weak. |
| Feature stream and C_002 controls | Complete | Sensitivity and interface findings documented; no architecture claim. |
| Full-track spectrogram and annotation recovery | Complete | Existing archives and annotations are available; no regenerated data used here. |
| Explore This cache checkpoint identity | Complete | Historical cache is consistent with official fold-0 SHA `fa5373…2e2a9bc`, not the local reproduction. |
| S1-6000 on fresh official fold-0 features | Complete | Same 829 development task rows; no material aggregate change; small standalone-downbeat decline. |
| Variable-duration implementation | Verified | Feature extraction and temporal assembly were checked at 5, 10, 20, and 30 seconds; S1 predictive quality remains reported only on the fixed 5-second panel. |
| Independent evaluation | Not completed | No eligible manifest; keep sealed. |
| Full training lineage from random init | Blocked | DeSTA V2 weights/recipe missing. |
| Clean implementation parity | Complete | One-crop tensor parity and byte-identical 829-row predictions. |
| Project license and public release | Outstanding | Choose license and verify upstream notices before any redistribution. |

## Artifact map

- Canonical scores and checkpoint identities: `docs/RESULT_LEDGER_20261205.md`, `results/common_development_scores.json`.
- Frozen protocol and hashes: `docs/FINAL_EVALUATION_PROTOCOL_20261205.md`, `docs/FINAL_EVALUATION_PROTOCOL_20261205.freeze.json`.
- Historical final comparison and C0/C1/C2: `docs/FINAL_CHARACTERIZATION_20261205.md`, `docs/FINAL_METHODS_ADDENDUM_20261205.md`.
- External resources and eligibility: `docs/RESOURCE_RECOVERY_AUDIT_20261205.md`.
- Training lineage: `docs/TRAINING_LINEAGE_20261205.md`.
- Source/API audit and licensing status: `docs/IMPLEMENTATION_AUDIT_20261205.md`.
- Parity raw outputs and comparison: `docs/PARITY_VERIFICATION_20261205.md`, `results/parity/`.
- Original historical research source and raw experiments: preserved S3 research archive, under its `research/`, `runs/`, and `artifacts/` directories; no destructive cleanup was performed.

## Targeted implementation status (2026-12-06)

Current implementation status is consolidated in [PUBLICATION_HANDOVER_20261206.md](docs/PUBLICATION_HANDOVER_20261206.md). It records exact forward/logit and 829-row parity, historical S1 continuation semantics, current source counts, both isolated target-only prototypes, and the remaining CUDA backward reproducibility limitation.
