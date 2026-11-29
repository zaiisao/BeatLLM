# Experimental registry and history

This registry points to preserved historical workspaces rather than copying
their exploratory scripts. Paths refer to the read-only source workspace at
`/data/ssd0/jaehoon/codex-home/Documents/Codex/2026-11-25/files-pasted-by-the-user-project`
unless otherwise noted. Results are historical development evidence, not
confirmatory findings.

| Experiment family | Primary reports / implementations | Current status | Migration treatment |
|---|---|---|---|
| Synthetic numerical encoding and tiny-set event communication | `reports/stage2a_synthetic_report.md`, `reports/stage2a_focused_feasibility.md`, `reports/tinyset_*`; `scripts/train_event_communication.py`, `scripts/run_tinyset_feasibility.py` | Useful evidence that an event encoder can communicate timestamps under memorization; generalization was not established by tiny-set success. | Preserve as legacy recipes and synthetic fixtures. No tiny-set training in migration. |
| Hierarchical and temporal-local representations | `reports/focused_feasibility_extension.md`, `reports/unseen_generalization_and_audio_prep.md`, `scripts/train_unseen_synthetic_generalization.py` | Shows feasibility and a bounded unseen synthetic test; not the present audio-to-language architecture. | Historical experiment records only. |
| Numerical prototypes / semantic alignment | `reports/stage1_answerability_semantic_audit.md`, `reports/architecture_comparison.md`, `src/musical_tokens/synthetic.py`, `src/musical_tokens/model.py` | Explored learned temporal vocabularies, numerical projections, task-conditioned semantics, and prototype-like encodings; not selected as the successful primary system. | Keep any exact state-token representation behind optional versioned interfaces only if existing checkpoints require it. |
| Instruction diversity and DeSTA-style teacher responses | `reports/instruction_dataset.md`, `reports/explore_this_instruction_audit_v1.md`, `reports/teacher_pipeline_audit.md`; `src/musical_tokens/teacher*.py`, `scripts/generate_explore_this_teacher.py` | Valuable task-generation pipeline; student inputs must be continuous features plus instruction and must not receive teacher metadata text. | Migrate schemas/templates and response validation; teacher API is not required by training or library import. |
| AlignBeat audio | `reports/alignbeat_audio_*.md`, `reports/alignbeat_actual_audio_pilot_v2.md`; `scripts/train_alignbeat_audio*.py`; code in `/home/jaehoon/measure-this/AlignBeat` | Actual-audio pilot exposed feature/access/generalization bottlenecks and differences in AlignBeat outputs. | Core exposes generic temporal features; external AlignBeat implementation stays in its own upstream/research project. |
| Explore This DeSTA V1 | `reports/explore_this_desta_diagnostic_report.md`; `scripts/train_explore_this_desta.py`; V1 feature cache/checkpoints | Initial 280-state joint-state interpretation incorrectly decoded combined indices as triangular states in derived beat features. | Retain for exact historical reproduction only; require explicit `legacy_v1` representation version. |
| Explore This DeSTA V2 | `reports/explore_this_desta_v2_report.md`; `src/musical_tokens/explore_this_interface_v2.py`; `scripts/train_explore_this_desta_v2.py` | Correct joint decomposition/marginalization and Grid-to-Subgrid coordinate alignment; adapter has 3,139,066 parameters. | Canonical upstream feature integration and compatibility reference. |
| Explicit absolute-time textual oracle | `reports/explicit_time_anchor_text_grid_report.md`; `scripts/evaluate_frozen_qwen_text_ceiling.py` | Demonstrates frozen Qwen can retrieve dense textual beat events at useful context lengths. | Preserve exact prompt and timestamp convention in tests/config. |
| Explicit-anchor audio-conditioned beat-only | `reports/explicit_anchor_musical_pilot_v1.md`, `reports/explore_this_explicit_anchor_full_fold0_v1.md`, continuation report; `scripts/train_explicit_anchor_full_fold0.py`, `scripts/run_explicit_anchor_musical_pilot.py` | Audio-conditioned beat timestamp generation through the V2 adapter and native Qwen timestamp embeddings; 1k full-data checkpoint is the selected beat-only reference. | Canonical end-to-end inference/training path. |
| Joint beat/downbeat generation | `reports/explore_this_joint_downbeat_report.md`, annotation audit; `scripts/train_explicit_anchor_joint_downbeat.py` | Adds beat-only, downbeat-only, and typed joint output tasks without adding an event head. Annotation availability and cross-answer consistency are separate concerns. | Shared task format and same model/trainer, with exact historical prompt templates. |
| Probabilistic rhythmic-semantic mixtures | `reports/explore_this_rhythmic_probability_semantic_accessibility_v1.md`; `src/musical_tokens/explore_this_interface_v2.py` | Optional experiments over posterior marginals and native embedding mixtures; no established superiority over neutral continuation. | Optional representation module; never default silently. |
| Donor/counterfactual/component controls | `reports/explore_this_desta_v2_report.md`, `reports/explore_this_post_v2_bottleneck_investigation.md`, `reports/cross_llm_rhythmic_reasoning_report.md`; matching/evaluation scripts | Establishes input dependence, nuisance sensitivity, and component sensitivity under intervention; inference-time ablations are not causal retraining ablations. | Consolidate in reusable evaluation controls and preserve raw outputs separately. |
| Timestamp precision and beat insertion | `reports/explicit_anchor_pilot_decline_diagnosis.md`, `reports/explore_this_explicit_anchor_full_fold0_continuation_v1.md`; parsing/metric scripts | Timestamp quantization, strict vs recoverable parsing, insertion/meter errors, and generation termination have distinct protocols. | Canonical integer-frame parser/scorer plus named historical scoring policies. |
| Coverage-first fold-0 continuation | `reports/explore_this_explicit_anchor_full_fold0_continuation_v1.md` and matching `checkpoints/` run configs/logs | A bounded continuation from the selected 1k model to 3k was documented; schedule and unique recording exposure are explicit. | Reproduction config and sampler state; no automatic continuation. |
| Rhythmic reasoning across LLMs | `reports/cross_llm_rhythm_v1/cross_llm_rhythmic_reasoning_report.md` | Text-based comparisons show event retrieval is easier than some relational tasks; narrow screening only. | Analysis record; no additional backbone implementation in core. |
| Hierarchical AlignBeat / Measure This recovery | `/home/jaehoon/measure-this/*_REPORT.md`, `/home/jaehoon/measure-this/hierarchical_alignbeat/`, annotation repo submodule | Separate rhythm research program with substantial reproducibility and structural decoding work. | External annotation submodule is pinned; source remains unmodified and is not copied into MusicLLM. |

## Research progression (condensed)

The early experiments asked whether timestamp information could survive learned
continuous representations and be accessed by a frozen language model. Several
numerical/prototype and synthetic variants either failed to provide reliable
free-generation access or only demonstrated tiny-set feasibility. Dense textual
timestamps then established a useful language-only numerical reference. The
Explore This V2 audit corrected a state-layout error in derived beat-frequency
features, and explicit absolute-time anchors made framewise musical features
available at corresponding native Qwen time-token positions. Full-population
fold-0 training established a stronger beat-only baseline. Subsequent
beat/downbeat and structured-reasoning experiments examine metrical structure,
annotation disagreement, and compositional operations.

Established results must remain scoped to their actual panel, crop-selection
policy, corpus, metric, and checkpoint. Annotation-selected crops can favor
nonempty excerpts; native local-maximum decoding differs from the official
structured decoder; and a successful donor swap demonstrates input dependence,
not necessarily accurate generalization. Hypotheses about specialized rhythmic
reasoning, richer supervision, or alternative encoders remain open questions.
