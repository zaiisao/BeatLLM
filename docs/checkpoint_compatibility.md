# Checkpoint compatibility

The historical experiment workspace currently exposes reports and source code but the audited `checkpoints/` directory contains only `.gitkeep`; no adapter or Explore This checkpoint tensor file was available at that path during this migration. Consequently, no old checkpoint was loaded in the new implementation and no complete model-level compatibility claim is made.

Hashes reproduced from existing reports and their required source paths are listed in `manifests/historical_artifacts.json`. They are provenance references, not verified hashes of files present in this checkout. Before reproducing a run, mount the exact artifact read-only, verify its SHA-256, and record the path in a local untracked manifest.

The new adapter has matching state-dict keys and 3,139,066 parameters. A CPU synthetic-input comparison against the historical adapter source produced bit-identical outputs and identical temporal coordinates/validity. This proves adapter code equivalence for that fixture, not equivalence of upstream feature extraction, interleaved Qwen embeddings, logits, generation, or final metrics.

New NPZ caches use the versioned `__metadata_json` schema. The legacy explicit-anchor flat NPZ format is available through an explicit manifest mode (`feature_cache_format: legacy_explicit_anchor_npz`) that also requires `feature_version`, `feature_context_scope: crop_local`, and crop duration. It refuses full-recording context. Legacy caches omit masks, so their historical Subgrid rows are treated as valid exactly as the old crop-cache writer stored them; the feature version is recorded and never inferred from the filename.

The model loader expects the audited Qwen3.5-9B revision and pinned Explore This checkout. A checkpoint must additionally identify V1/V2 feature mapping, Grid/Subgrid coordinates, crop-local/full-context input layout, semantic mode, timestamp formatting, dtype, and Qwen vocabulary/template. Checkpoints without optimizer, scheduler, sampler, and RNG state support inference but not exact resumption.
