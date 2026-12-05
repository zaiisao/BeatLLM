# BeatLLM canonical result ledger (development evidence, frozen 2026-12-05)

This ledger is tied to `docs/FINAL_EVALUATION_PROTOCOL_20261205.freeze.json`. Independent, confirmation, and GTZAN examples were not opened. All performance below is development evidence and should not be presented as independent generalization.

## Frozen candidate and identity

| Item | Identity |
|---|---|
| Primary candidate | S1 step 6,000, `runs/phase5_final/S1_scale_4000/step-006000.pt` |
| Candidate SHA-256 | `56eede4d576e82fd23928a604c3eb9f1553d0b0742e7d21b79cac9d65d8b78b2` |
| Reference checkpoints | S1-2000 `f85cbf0da2a484b9723e0a89ec9c238b22b48226e2f33fbe2d117430a1d30dc8`; C2-6500 `b1ae556ab9f459113ca0274615c476d953ba4b3aa3d3d898963d13de5406f10b`; D003-2500 `dc49f6e59dc414b78834a66f541b936f879667fe4c85cf4c0c46febd8b0eb79b`; T0-1000 `22918900e1ea30f1cf239985e8147698173d4f1163fe20237ea494334351ce5b`; T2-1000 `584a4b971e34377d2b59a6f1adf20d0ad6d55712a8f046c073e260c0381d2ab7` |
| Source revision at protocol freeze | `fa8469c8767b80f05738b932ae5a190d1ca612ff` |
| Qwen snapshot | Qwen3.5-9B, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Development manifest | 829 rows, SHA-256 `cc239dd00464cf373d4751af705d05c3f078c00c9c1af2891ac5cbeb72b84667`; 170 event crops, 319 QA rows |
| Scoring code | Continuous metric SHA `90af5a45751f6a12b85c755f65a96dbf54acfc6f7b48538c32674262ec5fd62c`; task-aware QA scorer SHA `b78af59cafb819dc21186873675e4a354e470eac91f449275f2ea99f51f20664` |

Full protocol and result JSON are in `docs/FINAL_EVALUATION_PROTOCOL_20261205.md`, `docs/FINAL_EVALUATION_PROTOCOL_20261205.freeze.json`, and `results/common_development_scores.json`.

Finalization provenance and implementation details are in `docs/TRAINING_LINEAGE_20261205.md`, `docs/RESOURCE_RECOVERY_AUDIT_20261205.md`, `docs/IMPLEMENTATION_AUDIT_20261205.md`, and `docs/PARITY_VERIFICATION_20261205.md`. The release implementation is byte-identical to the historical 829-row development generation output; raw replay and comparison metadata are in `results/parity/`. No independent or confirmation data have been accessed.

## Common development event panel

Continuous-time one-to-one matching against original unquantized annotation timestamps; recording-macro F1. F20/F50/F70 are separate tolerances. Values are not historical integer-frame metrics.

| System | Beat F20/F50/F70 | Standalone downbeat F20/F50/F70 | Joint beat F20/F50/F70 | Joint downbeat F20/F50/F70 |
|---|---|---|---|---|
| S1-6000 | .6425/.7875/.8026 | .5749/.6942/.7100 | .6680/.8024/.8198 | .5829/.6720/.6964 |
| S1-2000 | .6009/.7717/.7958 | .5816/.7071/.7212 | .5868/.7689/.7929 | .4970/.6390/.6572 |
| C2-6500 | .6282/.7830/.8070 | .5985/.7166/.7292 | .6273/.7683/.7922 | .5424/.6423/.6671 |
| D003-2500 | .4935/.7096/.7556 | .5029/.6723/.7013 | .4745/.7089/.7503 | .3873/.5543/.5750 |
| T0-1000 | .6248/.7721/.7977 | .3246/.4190/.4313 | .5993/.7413/.7628 | .1571/.1771/.1810 |
| T2-1000 | .5711/.7579/.7898 | .5608/.7033/.7224 | .5653/.7395/.7730 | .4736/.5789/.6066 |

Event panel: 170 crops from 170 recordings for each event task. See per-recording estimates and all precision/recall/count/timing fields in the common score JSON. Use paired recording-cluster percentile bootstrap, 20,000 resamples, seed 20261205; a gain is supported only when the full 95% interval is above zero. These reused development comparisons are descriptive, not independent confirmation.

## Recovered C_001 common comparison

Recovered from Fatcat: C_001 update-500 raw evaluation hash `ea2771cedff1e2580d024b87fb479d1e1f53cbd1a1beb29f54a5c4ad4b690aa2`, checkpoint hash `9a550b325b373f8bc8ccc6cf6fd2305a5ba30b4c56f49471f55845ea18e011e4`. All 170 row IDs and targets match the fixed development panel; all 170 annotation file hashes verified. Full provenance and outputs: `results/recovered_fatcat/c001_dev/`.

| System | Continuous beat F20/F50/F70 |
|---|---|
| C_001 update-500 | .7320/.8305/.8456 |
| S1-6000, same 170 crops | .6425/.7875/.8026 |

C_001−S1 paired F50 difference +.0430, 95% recording-cluster CI [+.0141,+.0733], n=170; F20 +.0895 [+.0563,+.1234], F70 +.0430 [+.0161,+.0716]. C_001 was selected on this same development panel, so intervals are descriptive and potentially optimistic. Historical integer-frame scores remain separate. No claim that S1 exceeds the conventional CNN is supported.

## Same-question QA and deterministic baselines

On common QA questions, S1-6000 direct audio-conditioned overall tempo recoverable accuracy is .307 (50/163), versus S1-2000 .190 (31/163), paired gain +.117 [+.049,+.184]. Frozen Qwen on oracle event text is .055; Qwen with textual Explore This/CNN/S1 events ranges .025–.043. Deterministic overall tempo from decoded event series: Explore This threshold .583, Viterbi .564, CNN .503, S1 events .485. For beats per complete bar: S1 direct .500; Qwen on oracle events .359; deterministic Explore This threshold .603, Viterbi .641. These show complementary direct continuous-input estimation versus weak LLM arithmetic, while deterministic decoded-event pipelines remain stronger on these metrics.

Full outputs and configuration details: `results/qa_access_combined_scores.json`, `results/qa_access_paired_bootstrap.json`, and `results/qa_access_deterministic_sidecars.json`.

### QA metric labels that must stay distinct

For the same 1,178 historical S1 responses, strict normalized full-string scoring is 412/1,178, task macro .349. Task-aware recoverable scoring accepts numeric/time tolerances and compound answers: 487/1,178, task macro .412. Predictions are identical; this is a scorer-definition change, mostly count, first/last, nearest, and local-tempo tasks. Label these strict exact and task-aware recoverable, respectively; never describe them as a model change.

Held-out compositions contain only 39 examples: S1-2000 scores 2/39 exact timestamps and 6/39 within 50ms; S1-6000 scores 9/39 within 50ms, with a paired interval including zero. Do not claim broad compositional generalization from this panel.

## Historical matched results and characterization

- B_002: random initialization .689 vs DeSTA initialization .568 beat F50 under the specific matched beat-only 1,000-update budget; difference −.121, 95% CI [−.177,−.065]. This is narrow evidence and does not establish general initialization superiority.
- C0/C1/C2, evidence retrieval, feature-stream sensitivity, C_002 soft-posterior text, event-preference and MDM findings are detailed in `docs/FINAL_CHARACTERIZATION_20261205.md` and `docs/FINAL_METHODS_ADDENDUM_20261205.md`.
- Inference-time feature zeroing is sensitivity analysis, not matched architectural ablation. Grid values were zeroed while Grid temporal coordinates and token slots remained; do not claim Grid is unnecessary.
- C2's relational gain is confounded by greater answer target-token exposure; it has poor compact operand retrieval/truncation and weaker joint event generation. No extra training is approved.
- Continuous-time metrics use original annotation seconds; historical integer-frame F scores use 50Hz frame conversion and the historical evaluator. Keep separate tables and definitions.

## Recommended paper placement

**Main paper:** frozen-backbone parameter-efficient alignment; corrected explicit temporal anchors and controlled meaningful-vs-neutral anchor evidence; S1-6000 on standardized continuous-time event metrics; task-aware relational/tempo QA; matched C_001 and native Explore This/conventional baselines; paired recording-cluster intervals; precise development-only scope.

**Supplement:** strict versus recoverable QA reconciliation; same-question oracle/text/deterministic reasoning controls; C_001 recovery provenance and full task decomposition; longer-context unavailability; feature-stream zeroing sensitivity; C0/C1/C2 and evidence interventions; historical integer-frame tables; output validity, counts and latency.

**Negative/historical results:** B_002 narrow initialization comparison; failed auxiliary and MDM objectives; C2 evidence retrieval failure; C_002 textual posterior baseline; prior relational mixture regressions. Include concise results where they explain method choices, with complete archival report linked.

**Future work / limitation:** no eligible independent dataset/artifact set is recovered; external generalization remains untested. Do not substitute development, confirmation, or GTZAN data.

### C_001 code/checkpoint identities after recovery

The frozen-protocol document recorded C_001 as unavailable at freeze time because its checkpoint/raw predictions had not yet been recovered. The subsequent authorized Fatcat recovery resolves that condition for development scoring. Checkpoint SHA-256 is `9a550b325b373f8bc8ccc6cf6fd2305a5ba30b4c56f49471f55845ea18e011e4`; original inference runner `scripts/run_c001.py` SHA-256 is `0fed0e8f74b9b51293c68ceec250abb4f214e2662fef2cc02553d05e92c567db`; model implementation `beatllm/conventional.py` SHA-256 is `7f07d4d4008e3683183cf0ec39a8031304b39beaf06ffa99b02111763c3dec8e`. The checkpoint and original runner remain in the preserved research/artifact store. No independent data were opened. Under the frozen protocol's conditional rule, C_001 is eligible as a predeclared conventional baseline if and when an authorized independent set is recovered; the model settings remain frozen.
