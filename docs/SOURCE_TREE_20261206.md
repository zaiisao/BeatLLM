# BeatLLM publication branch source inventory — 2026-12-06

This inventory covers the publication source, configuration, tests, documentation, and text-only archive files introduced or updated by `publication-cleanup`. It excludes the separate research manifests, runs, results, and local-only replay/source snapshots.

## Publication file inventory

```text
.gitignore
.gitmodules
README.md
COMPREHENSIVE_FINAL_REPORT_20261205.md
pyproject.toml
beatllm/__init__.py
beatllm/adapters/__init__.py
beatllm/adapters/multistream.py
beatllm/backbones/__init__.py
beatllm/backbones/qwen.py
beatllm/conventional.py
beatllm/data/__init__.py
beatllm/data/datasets.py
beatllm/data/features.py
beatllm/data/sampling.py
beatllm/encoders/__init__.py
beatllm/encoders/base.py
beatllm/encoders/explore_this.py
beatllm/evaluation/__init__.py
beatllm/evaluation/baselines.py
beatllm/evaluation/continuous.py
beatllm/evaluation/controls.py
beatllm/evaluation/metrics.py
beatllm/evaluation/parsing.py
beatllm/evaluation/runner.py
beatllm/model.py
beatllm/representations/__init__.py
beatllm/representations/semantic.py
beatllm/representations/temporal.py
beatllm/tasks/__init__.py
beatllm/training.py
configs/data/example_manifest_schema.json
configs/inference_s1_6000.yaml
configs/model/qwen3_5_9b.yaml
configs/official_explore_this_fold0.yaml
configs/reference_s1_6000.yaml
docs/FINAL_CHARACTERIZATION_20261205.md
docs/FINAL_EVALUATION_PROTOCOL_20261205.freeze.json
docs/FINAL_EVALUATION_PROTOCOL_20261205.md
docs/FINAL_METHODS_ADDENDUM_20261205.md
docs/FINAL_REPRODUCIBILITY.md
docs/HISTORICAL_RESEARCH_REVIEW_20261201.md
docs/IMPLEMENTATION_AUDIT_20261205.md
docs/PARITY_VERIFICATION_20261205.md
docs/PUBLICATION_CLEANUP_REPORT_20261205.md
docs/PUBLICATION_HANDOVER_20261206.md
docs/RESOURCE_RECOVERY_AUDIT_20261205.md
docs/RESULT_LEDGER_20261205.md
docs/SOURCE_REVIEW_20261206.md
docs/SOURCE_TREE_20261206.md
docs/TARGETED_IMPLEMENTATION_CLEANUP.md
docs/TRAINING_LINEAGE_20261205.md
docs/VERIFICATION_AND_TRAINING_MODES_20261206.md
docs/VERIFICATION_REPRODUCIBILITY_20261206.md
docs/architecture.md
docs/artifact_recovery.md
docs/checkpoint_compatibility.md
docs/experimental_history.md
docs/final_verification.md
docs/migration_audit.md
docs/migration_report.md
docs/reproducibility.md
research_archive/README.md
research_archive/beatllm_model_with_semantic_frame_experiments.py
research_archive/reproducibility/target-only-manual-head-projection.patch
research_archive/reproducibility/target-only-qwen-projection.patch
research_archive/reproducibility/target_only_manual_head/test_qwen_target_only_projection.py
scripts/_common.py
scripts/build_instruction_manifest.py
scripts/evaluate.py
scripts/extract_features.py
scripts/inference.py
scripts/prepare_data.py
scripts/score_continuous.py
scripts/score_qa.py
scripts/train.py
tests/test_generation_output.py
tests/test_qwen_target_only.py
tests/test_temporal_variable_duration.py
tests/test_training_checkpoint_modes.py
```

## Python module line counts

### `beatllm/` — 26 Python files, 2744 lines

| File | Lines |
|---|---:|
| `beatllm/__init__.py` | 4 |
| `beatllm/adapters/__init__.py` | 2 |
| `beatllm/adapters/multistream.py` | 70 |
| `beatllm/backbones/__init__.py` | 2 |
| `beatllm/backbones/qwen.py` | 91 |
| `beatllm/conventional.py` | 110 |
| `beatllm/data/__init__.py` | 2 |
| `beatllm/data/datasets.py` | 153 |
| `beatllm/data/features.py` | 202 |
| `beatllm/data/sampling.py` | 130 |
| `beatllm/encoders/__init__.py` | 2 |
| `beatllm/encoders/base.py` | 75 |
| `beatllm/encoders/explore_this.py` | 352 |
| `beatllm/evaluation/__init__.py` | 2 |
| `beatllm/evaluation/baselines.py` | 44 |
| `beatllm/evaluation/continuous.py` | 30 |
| `beatllm/evaluation/controls.py` | 60 |
| `beatllm/evaluation/metrics.py` | 93 |
| `beatllm/evaluation/parsing.py` | 109 |
| `beatllm/evaluation/runner.py` | 211 |
| `beatllm/model.py` | 221 |
| `beatllm/representations/__init__.py` | 2 |
| `beatllm/representations/semantic.py` | 95 |
| `beatllm/representations/temporal.py` | 227 |
| `beatllm/tasks/__init__.py` | 209 |
| `beatllm/training.py` | 246 |

### `scripts/` — 9 Python files, 972 lines

| File | Lines |
|---|---:|
| `scripts/_common.py` | 40 |
| `scripts/build_instruction_manifest.py` | 226 |
| `scripts/evaluate.py` | 72 |
| `scripts/extract_features.py` | 101 |
| `scripts/inference.py` | 56 |
| `scripts/prepare_data.py` | 53 |
| `scripts/score_continuous.py` | 32 |
| `scripts/score_qa.py` | 104 |
| `scripts/train.py` | 288 |

### `tests/` — 4 Python files, 669 lines

| File | Lines |
|---|---:|
| `tests/test_generation_output.py` | 46 |
| `tests/test_qwen_target_only.py` | 72 |
| `tests/test_temporal_variable_duration.py` | 267 |
| `tests/test_training_checkpoint_modes.py` | 284 |

### `research_archive/` — 2 Python files, 319 lines

| File | Lines |
|---|---:|
| `research_archive/beatllm_model_with_semantic_frame_experiments.py` | 256 |
| `research_archive/reproducibility/target_only_manual_head/test_qwen_target_only_projection.py` | 63 |

Production implementation total: **35 Python files, 3716 lines**.
