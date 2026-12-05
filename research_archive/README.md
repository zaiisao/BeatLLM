# Archived BeatLLM research artifacts

`beatllm_model_with_semantic_frame_experiments.py` preserves the historical
semantic-projection and dense frame-classification model. Package-relative
imports and the full pre-targeted source context are documented in the
publication handover; the complete original source snapshot remains in the
original local worktree and is not part of this publication branch.

Two text-only target-only vocabulary-projection prototypes are retained for
research review:

- `reproducibility/target-only-qwen-projection.patch` uses the pinned
  Transformers `logits_to_keep` route.
- `reproducibility/target-only-manual-head-projection.patch` selects decoder
  hidden states and applies the LM head only at target-prediction positions;
  its tiny-Qwen test is under `target_only_manual_head/`.

Both are disabled by default and remain experimental. Their numerical and
performance results are distinguished in the publication handover. The raw
829-row replay and the exact source/worktree archives are retained locally,
with hashes recorded in that report, and are excluded from this branch.
No checkpoint, feature cache, source dataset, annotation file, or row-level
prediction file is included here.
