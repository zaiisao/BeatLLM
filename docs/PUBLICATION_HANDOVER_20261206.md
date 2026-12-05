# BeatLLM publication handover and verification — 2026-12-06

## Current status and scope

This is the authoritative implementation and regression report for the publication worktree. The selected publication baseline is the frozen S1-6000 adapter and its 5-second development protocol. It is distinct from the ongoing variable-length/length-generalization research in a separate checkout. No training or architecture search was started for this handover, and the research checkout was not edited. The ordinary full-vocabulary projection remains the selected implementation. No public push or merge was made.

The implementation’s method path is Explore This V2 spectrogram streams → one-pass encoder extraction → multistream adapter → crop-relative temporal anchors → frozen Qwen3.5-9B → ordinary autoregressive cross-entropy or generated response. Five-second anchor/token construction and the 829-row output replay are exact against the saved S1-6000 baseline. Duration handling and extraction were exercised at 5, 10, 20, and 30 seconds; these checks establish implementation compatibility, not predictive-quality claims for longer contexts. The S1-6000 publication scores use the fixed 5-second panel. Separate length-generalization research results must be integrated and reported as a distinct experiment.

## Current source tree and tests

The current production tree contains 35 Python files: 26 package files and 9 scripts, totaling 3,716 lines. Current per-module counts and the full file inventory are in [SOURCE_TREE_20261206.md](SOURCE_TREE_20261206.md). The requested eight-module source review is preserved in [SOURCE_REVIEW_20261206.md](SOURCE_REVIEW_20261206.md).

The existing CPU suite completed with **32 passed, 1 skipped**. The skip is the optional tiny-Qwen test because Transformers is absent from the CPU test environment; the test had previously passed in the recovered Qwen environment. The focused checkpoint mode file reports 19 passed. Tests cover variable duration and temporal boundaries, exact resume equivalence for randomized and fixed-order manifests, training-mode distinctions, generation output contracts, and task/target helpers. No packages were installed.

## S1-6000 manifest task distribution

I counted the labels directly in the actual 4,000-row S1 continuation manifest. Its SHA-256 is `c2da2dd12480be3595a1204f53c9d1400b053f54b14c9e20e7d9b70a3ce2428e`. The 20 `task` labels group as follows; the grouping is descriptive, while the exact manifest labels and counts are the primary evidence.

| Descriptive family | Exact task labels and rows | Total |
|---|---|---:|
| Event-list generation | `beat_list` 400; `downbeat_list` 400; `joint_list` 400 | 1,200 |
| Direct overall rhythm answers | `overall_tempo` 400; `beats_per_complete_bar` 400 | 800 |
| Event location and bar relation | `first_after` 138; `last_before` 138; `nearest` 138; `beat_position` 140; `same_bar` 138 | 692 |
| Beat/downbeat status and counts | `is_downbeat` 138; `not_downbeat` 138; `last_before_is_downbeat` 100; `count_beats` 138; `count_downbeats` 138; `count_beats_and_downbeats` 100 | 752 |
| Tempo and interval QA | `local_tempo` 138; `compare_tempo` 140; `tempo_trend` 138; `beats_between_downbeats` 140 | 556 |
| **Total** | **20 labels** | **4,000** |

The five 400-row core labels (`beat_list`, `downbeat_list`, `joint_list`, `overall_tempo`, `beats_per_complete_bar`) account for 2,000 rows. The other 2,000 rows cover relational and direct rhythmic questions across 15 labels. The manifest’s `task_family` field is not a usable broad-family taxonomy: it is missing on 2,000 rows and duplicates the specific task label on the remainder. The label audit avoids interpreting that field as five broad families.

## Historical training and checkpoint semantics

The recovered S1-2000 → S1-6000 recipe is **training-phase continuation with a fresh schedule and fresh data/RNG state**:

- S1-2000 initialized from D_003 adapter weights only and used a fresh optimizer.
- S1-6000 restored the S1-2000 adapter and AdamW optimizer state, reset the learning rate, and created a new 4,000-update cosine schedule.
- It started a fresh fixed-order sampler at manifest row 0 and fresh RNG state. The global optimizer update counter continued from 2,000 to 6,000; the new sampler consumed 4,000 rows.

This was checked against the historical S1 config, trainer branch, both checkpoint payloads, and the manifest. The exact launch command was not preserved in the available shell history. Do not describe S1 as restoring sampler/RNG state.

The release trainer exposes four distinct operations: `weights_only` loads adapter weights with fresh optimizer/scheduler/sampler/RNG; `exact_resume` restores all required states and the data cursor and errors if state/signature is missing; `phase_continuation` restores optimizer/sampler/RNG and creates a fresh schedule; `s1_continuation` reproduces the verified historical S1 behavior. The S1 mode alone accepts legacy `step` as the global update counter; it does not infer updates from presentation counts. New checkpoints record phase update and manifest origins, so exact resume after a phase continuation validates phase-relative manifest progress.

## Frozen identities and reproducibility archive

| Artifact | Identity |
|---|---|
| Selected adapter | S1-6000, SHA-256 `56eede4d576e82fd23928a604c3eb9f1553d0b0742e7d21b79cac9d65d8b78b2` |
| Historical S1-2000 source checkpoint | SHA-256 `f85cbf0da2a484b9723e0a89ec9c238b22b48226e2f33fbe2d117430a1d30dc8` |
| Frozen Qwen3.5-9B snapshot | revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Official Explore This fold-0 checkpoint | SHA-256 `fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc` |
| S1 continuation manifest | 4,000 rows; SHA-256 `c2da2dd12480be3595a1204f53c9d1400b053f54b14c9e20e7d9b70a3ce2428e` |
| Development replay | 829 rows; output SHA-256 `84bb1b5343623cc538a6291a48db9cf4c8029a6d4542bae052e582deadb1e665` |

The S1-6000 raw output (`targeted-replay829-20261206.jsonl`, SHA-256 `84bb1b5343623cc538a6291a48db9cf4c8029a6d4542bae052e582deadb1e665`) and row comparison (`targeted-replay829-comparison-20261206.json`, SHA-256 `6cd89e32fe0a4b02d525ca9223ca359d4b28d1cffe37b9ea35a73af2544233b7`) remain in the original full local worktree only. They are intentionally absent from this sanitized publication branch because row-level outputs include development labels/identifiers. The original pre-targeted source tar and full worktree patch are retained in that same local worktree (hashes below) and excluded from this branch because they contain stale bytecode and historical host-specific documentation paths; the code itself remains captured by the source review and local Git history. The clean source implementation, tests, docs, and small textual prototype patches are what the local commits contain. The replay compared byte-for-byte with the saved historical output: 0/829 rows drifted, including raw token IDs/text, EOS and truncation, lengths, and parsed beat/downbeat predictions. The local pre-targeted source snapshot and full patch have SHA-256 `d4bb1db14d1d341dd3a502ed941a93fe43ad851d408211b5fd169295fd163241` and `6f5643f2ef1bae4c5a4e0a674a7ee4429e01291dad288b0296e2c3813d27db9b`. The snapshot is based on Git revision `181a1faa17bfdd0306f144ed4cebd2bfd0a165f0` plus the pre-targeted uncommitted publication state; both remain only in the original local worktree. The semantic-projection/frame-classification historical model and its complete package import context remain included in the text-only `research_archive/` directory on this branch. Checkpoints, feature caches, source datasets, and annotations are not included in the intended release commits.

## Regression results and numerical limits

- The full 829-row cached-input S1-6000 replay is byte-identical to baseline.
- On Qwen3.5-9B with the same checkpoint and cached input, a one-row comparison found exact adapter latents, temporal coordinates, complete Qwen input embeddings and attention mask, teacher-forced logits, CE, generated IDs, and parsed response. Qwen parameters remained frozen; all 53 adapter state keys loaded strictly.
- The old/current adapter backward comparison was not exact: maximum gradient difference `0.001604`, gradient L2 difference `0.09287`, and AdamW maximum update difference `4.0054e-5`. These measurements do not establish optimizer-update equivalence.
- Fresh official-checkpoint Explore This extraction reproduced historical stream values, coordinates, masks, native activations, and feature selection on authorized 5-, 10-, 20-, and 30-second crops. In a CPU benchmark, one-pass extraction reduced the 30-second median from 1.333 s to 0.762 s and process peak RSS from 929,444 KiB to 756,132 KiB. No GPU extraction benchmark was run.
- Cached timestamp IDs plus batched embedding lookup reduced the measured 250-frame CPU anchor assembly median from 19.153 ms to 0.360 ms. Five-second masks, timestamp text/IDs, latent ordering, embeddings, and anchor controls remained unchanged; nonstandard rates/durations, ties, padded sequences, and exclusive boundaries are covered by regression checks.

CUDA backward reproducibility remains a limitation. The available Qwen fallback reported nondeterministic behavior for `cumsum_cuda_kernel` in `torch_chunk_gated_delta_rule`; enabling deterministic algorithms failed at that operation. Repeated full-path and alternative-projection gradient measurements varied. Forward logits and CE parity are exact in the measured comparison, but no exact optimizer update claim is made.

## Target-only vocabulary projection: two isolated prototypes

The ordinary full-vocabulary projection is the publication default and is used for the S1-6000 baseline/replay. The training flag defaults to false. Two experimental ways to avoid vocabulary projection at non-target positions are preserved separately; neither is a release requirement.

1. **Transformers `logits_to_keep` route.** It passes the causal target-prediction indices to the pinned Qwen implementation while preserving the complete decoder input. For prompt length `P` and target length `L`, positions are `[P-1, …, P+L-2]`; the appended EOS is the final target and remains supervised. The patch is [`target-only-qwen-projection.patch`](../research_archive/reproducibility/target-only-qwen-projection.patch), SHA-256 `5113b36eb8ee73bc6be1feaf877369dac0ac26fbe9b1e0d1e878810076f3090a`. A one-step Qwen3.5-9B check measured 3.362 s/full versus 2.949 s/target-only and peak allocation 47.71 versus 45.49 GB. Selected logits and loss matched exactly; gradient and AdamW updates did not. The full/target-only adapter gradient L2 difference was `0.39186`, and the maximum AdamW update difference was `4.0054e-5`. This prototype remains off by default.
2. **Manual decoder-hidden-state selection and `lm_head` route.** It calls the decoder body on the same full sequence, selects the same causal hidden rows, then applies the vocabulary head only to those rows. Its patch is [`target-only-manual-head-projection.patch`](../research_archive/reproducibility/target-only-manual-head-projection.patch), SHA-256 `f902189b04954857b1f5a281ba59d0b6ceb49efd2b9e2e20f75968872f9ab706`; the matching tiny-Qwen test is in `target_only_manual_head/`. The recorded three-update benchmark was 3.212 s/update and 45.116 GiB aggregate peak allocation for full projection versus 3.098 s/update and 42.443 GiB for manual selection. Full and selected logits/CE matched. The reported gradient relative L2 error was 1.7323%; the one-step AdamW update relative L2 error was 14.3457% (maximum difference `3.9997e-5`). This is not optimizer parity and remains isolated in the research archive.

These prototypes use different implementation routes and measured setups; their timings and memory values are not directly comparable. Their unresolved backward differences do **not** block release of ordinary full projection.

## Environment and evaluator integration

Regression used existing environments without installation: the Qwen environment (Python 3.11.15, PyTorch 2.5.1+cu121, Transformers 5.12.1; CUDA available; four visible devices) and the CPU test environment (Python 3.10.22, PyTorch 2.7.1+cu118, NumPy 1.24.3, pytest 9.1.1; Transformers unavailable). The Qwen3.5 fused FLA/causal-conv1d path was unavailable in the measured run, so PyTorch fallback kernels were used. GPU measurements used A6000 resources while avoiding the GPU occupied by active research.

The release `beatllm/evaluation/continuous.py` is a compact pair matcher. The research session’s canonical end-to-end evaluator is `research/phase3_temporal/continuous_time_eval.py` (SHA-256 `90af5a45751f6a12b85c755f65a96dbf54acfc6f7b48538c32674262ec5fd62c`), used by `research/phase5_final/score_common_development.py` (SHA-256 `748002fe9947e86ea452e538cff4d1de25ab94d8ededae2b4a33c5466be997da`). Event membership, prediction parsing, crop rules, tie-breaking, aggregation, and QA handling must be integrated against those exact canonical sources and tests; this work did not redefine scoring. App thread listing/messaging was unavailable and the session ID was not provided, so the integration handoff is documented here rather than sent to the active session. The research checkout remains unchanged.

## Variable-length research handover

The verified publication path derives crop extent from valid native frames and frame rate, checks crop/coordinate agreement, preserves frame coordinates and exclusive crop boundaries, and accepts variable-length features. It does not implement or claim a length-generalization training method. The scientifically validated research integration point is the input-duration/crop sampler and manifest policy feeding feature extraction and temporal anchoring; the S1 checkpoint, objective, five-second baseline manifest, and evaluation protocol remain frozen. When the research session validates a length-distribution or sampling change, integrate it as a separate config/mode with its own manifest hash and exact-resume signature, preserve the existing target/objective, and compare against the frozen S1-6000 baseline under the canonical continuous-time evaluator. Do not overwrite S1 scores with variable-length research outcomes.

## Local release gates

The filtered publication branch is based on the existing GitHub main commit and contains the verified source/docs snapshot without the research-manifest history. The target-only prototypes remain optional research artifacts. License selection and upstream notice review remain required before any public distribution. No checkpoint, dataset, feature cache, or private machine path belongs in the intended public artifact set.
