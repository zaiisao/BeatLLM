# BeatLLM final evaluation protocol — frozen 2026-12-05

## Freeze status

This protocol is frozen before any independent evaluation data was opened. The freeze record is FINAL_EVALUATION_PROTOCOL_20261205.freeze.json and stores the protocol SHA-256, candidate checkpoint SHA-256, source revision, metric code hashes, and the fixed development-manifest hash. Any later change to eligibility, prompts, decoding, targets, endpoints, systems, or statistical procedures requires a new version before reading independent labels or predictions.

The evaluation set must be a pre-existing authorized independent split. Before generating predictions, create and hash an eligibility manifest containing its recording IDs, crop offsets, durations, corpus labels, split provenance, and annotation-file hashes. Include all eligible examples under the rules below; do not select recordings or crops by model performance. If there is no eligible independent manifest and audio-derived feature cache, report the independent evaluation as unavailable. Confirmation and GTZAN remain excluded.

## Candidate and references

Primary candidate:

- S1 step 6,000: runs/phase5_final/S1_scale_4000/step-006000.pt
- SHA-256: 56eede4d576e82fd23928a604c3eb9f1553d0b0742e7d21b79cac9d65d8b78b2
- Configuration: research/phase5_final/S1_scale_4000.yaml
- Frozen Qwen snapshot revision: c202236235762e1c871ad0ccb60c8ee5ba337b9a
- Adapter and Qwen are fixed; Explore This and Qwen remain frozen.

Secondary references, not candidate-selection alternatives:

- S1 step 2,000, SHA-256 f85cbf0da2a484b9723e0a89ec9c238b22b48226e2f33fbe2d117430a1d30dc8
- C2 step 6,500, SHA-256 b1ae556ab9f459113ca0274615c476d953ba4b3aa3d3d898963d13de5406f10b

Saved relevant baselines for common scoring include D_003 step 2,500, specialized T0 and T2 step 1,000, native Explore This threshold/Viterbi, frozen-Qwen hard-event and posterior-table text, and deterministic answers from decoded events. Their checkpoint and raw-output hashes are recorded in the artifact manifest. C_001 CNN is an intended conventional reference, but its checkpoint and raw predictions are absent from the reconstructed S3 workspace. Its historical integer-frame result is not substituted for a common continuous-time score.

## Eligibility and input construction

1. Use only the independent split explicitly authorized in the project’s data manifest. Exclude every recording assigned to training or development, all confirmation data, and all GTZAN data.
2. The primary comparison is on 5.0-second crops because the trained interface and available validated features are crop-relative 5-second inputs. Use an official predeclared crop manifest where provided. If only full recordings are supplied, use windows starting at 0, 5, 10, … seconds and discard an incomplete tail; do not use annotation times to choose windows.
3. Preserve original continuous annotation timestamps for event scoring. Derive QA targets only through the existing deterministic target functions and fixed interval/bar/tempo definitions.
4. The question wording and task target definitions are frozen to the corresponding authorized development definitions. No prompt tuning, threshold search, crop selection, or checkpoint selection is allowed after independent data are opened.
5. If the independent set lacks an audio-derived feature cache, only the documented model-independent audio-feature pipeline may be run; no labels may enter feature construction. If this cannot be executed from available authorized audio, do not substitute unrelated 5-second cache crops.

## Inference settings

- S1-6k: use the pinned S1 configuration, V2 crop-relative temporal coordinates, 50 Hz timestamp anchors, and two-decimal timestamp serialization.
- Qwen: local pinned 9B snapshot, BF16, greedy decoding (do_sample=false), thinking disabled, EOS enabled, max_new_tokens=256. No prompt or token-budget tuning.
- Explore This threshold: pinned native threshold decoder at 0.5.
- Explore This Viterbi: pinned native implementation, transition probability 0.1.
- CNN/C_001: include only if the historical model/checkpoint and inference code are recovered and hashed before the independent evaluation manifest is opened. Otherwise report it unavailable; do not retrain it for this protocol.
- Deterministic QA: compute answers from the exact decoded event sequence using the frozen target functions. No answer correction by a language model.

Generate each system’s predictions once. Save raw responses/logits as applicable, EOS and truncation flags, full configuration, checkpoint/model revision, GPU, and prediction-file hash.

## Primary endpoints

Report event and QA results separately; neither can substitute for the other.

### Event estimation

- Continuous-time one-to-one event matching against original annotations at 20, 50, and 70 ms.
- Report beat-list and downbeat-list separately from typed joint beat/downbeat output.
- For each task and tolerance report recording-macro and pooled-micro precision, recall, and F1; strict-format F1; matched-event timing MAE; predicted/reference counts; missing and additional events; and exact count accuracy.
- Report standalone-to-joint cross-question agreement, downbeat phase, and beat/downbeat compatibility.
- Historical integer-frame scores may be included only in a separate table labeled with their evaluator and frame tolerance. Never combine them with continuous-time metrics.

The principal event endpoint is recording-macro joint beat F50 and joint downbeat F50, shown as separate values. Standalone event scores are co-reported.

### Rhythmic QA

- Use the shared task-aware recoverable scorer with the same target definitions and tolerances used in the common development score.
- Report exact/recoverable accuracy, task-macro results, numerical error, strict-format validity, EOS, truncation, and answer length by task family.
- Report temporal selection, interval/bar questions, local/overall tempo, comparisons/trends, and composed questions separately when present.
- No broad composition-generalization claim may rest on the 39-example panel alone.

### Baselines and paired uncertainty

- Compare the primary S1 candidate with the eligible saved references listed above, native Explore This threshold/Viterbi, C_001 if recoverable, Qwen textual event inputs, and deterministic computation from each applicable event source.
- Use a paired recording-cluster percentile bootstrap with 20,000 resamples and seed 20261205. Resample recordings, retaining all crops/tasks for a sampled recording. Report 95% intervals for paired differences and the number of recordings.
- A positive claim requires the full paired 95% interval to be above zero. Describe other estimates as inconclusive. These intervals are descriptive and do not correct for the prior reuse of the development set.

## Prohibited adaptations and stopping

No training, fine-tuning, preference/MDM/evidence-first losses, optimizer updates, independent prompt search, per-system threshold tuning, post-result crop exclusions, or automatic budget extension. If a required source/checkpoint or eligible data is missing, document it and stop that comparison. Preserve the raw predictions and all failed/diagnostic outputs.

## Reproducibility references

- Fixed development manifest SHA-256: cc239dd00464cf373d4751af705d05c3f078c00c9c1af2891ac5cbeb72b84667
- Continuous-time metric implementation: research/phase3_temporal/continuous_time_eval.py
- Task-aware QA scoring implementation: research/phase5_final/score_qa_access.py
- Common development score: runs/final_characterization/common_development_scores.json
- Artifact manifest: runs/final_characterization/artifact_manifest.json
- Source revision at freeze: fa8469c8767b80f05738b932ae5a190d1ca612ff
- Existing uncommitted historical research artifacts are preserved; this protocol is tied to the listed file hashes rather than an assertion of a clean working tree.
