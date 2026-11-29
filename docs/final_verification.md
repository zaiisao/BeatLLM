# Final verification status

## Completed without GPU

* Recovered historical checkpoints, Qwen snapshot, caches, development manifests, predictions, and reports from their configured locations. No historical files were changed or copied.
* Recomputed and matched the reported SHA-256 values for the three principal checkpoints: fold-0 Explore This, V2 DeSTA 10,000 presentations, and full-data explicit-anchor update 1,000.
* Compared the pinned Explore This source to the historical clone: same commit, official remote, clean tree, and no tracked source modifications.
* Replayed stored full-data fold-0 predictions through BeatLLM's canonical integer-frame scorer. The 170-record update-1,000 aggregate reproduces the saved recoverable scores: F20 .732859, F50 .778360, F70 .799009. The 750, 1,500, 2,000, 2,500, 3,000 and native-decoder records were also replayed; values and provenance are in the artifact manifest and historical reports.
* `scripts/regression_compare.py` is an executable bounded old/new GPU regression. It loads the historical script dynamically without calling its training entry point, uses identical saved crops, the same checkpoint and single Qwen instance, and records adapter-output, interleaved-input, teacher-forced-logit, greedy-token, parsed-event, and metric comparisons. Default limit is eight records; pass `--limit 170` for the complete panel.
* Python compilation and CPU tests pass: 20 passed.

## Not completed

The end-to-end regression was not run. At inspection, all four GPUs were already at 99–100% utilization, with approximately 8–10 GB free per device, so loading a 9B model and running generation risked interfering with active jobs. No processes were stopped. Therefore no equivalence claim is made for Qwen embeddings/logits, generated tokens, or end-to-end metrics. Only adapter-level synthetic equivalence and saved-prediction metric replay are established.

Run when a GPU is available:

```bash
cd /data/ssd0/jaehoon/codex-home/Documents/Codex/BeatLLM
PYTHONPATH=. python scripts/regression_compare.py \
  --historical-root /data/ssd0/jaehoon/codex-home/Documents/Codex/2026-11-25/files-pasted-by-the-user-project \
  --checkpoint /data/ssd0/jaehoon/codex-home/Documents/Codex/2026-11-25/files-pasted-by-the-user-project/checkpoints/explore_this_explicit_anchor_full_fold0_v1/updates-1000.pt \
  --qwen /data/ssd0/jaehoon/models/Qwen3.5-9B \
  --cache /data/ssd0/jaehoon/codex-home/Documents/Codex/2026-11-25/files-pasted-by-the-user-project/cache/explore_this_explicit_anchor_full_fold0_v1 \
  --predictions /data/ssd0/jaehoon/codex-home/Documents/Codex/2026-11-25/files-pasted-by-the-user-project/checkpoints/explore_this_explicit_anchor_full_fold0_v1/evaluation-1000-full-development-170.json \
  --output /tmp/beatllm-regression-1000.json --limit 8
```

The exact command paths should be checked against the artifact manifest if storage is remounted. This is inference-only; it does not initialize an optimizer or write to the original workspace.

## Preservation

No new training was performed. Sealed confirmation, GTZAN, and test data were not accessed. The old experiment checkout and its checkpoints/predictions were read-only. BeatLLM has no configured remote; all migration changes are local.

