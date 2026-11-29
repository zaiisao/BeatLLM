# Checkpoint compatibility

Historical adapter, Explore This, and Qwen artifacts were recovered from the original configured storage paths after the initial checkout-only audit. Their locations and SHA-256 status are listed in `manifests/historical_artifacts.json`. The original files remain read-only and were not copied into this repository.

The principal fold-0 Explore This, V2 DeSTA 10k, and explicit-anchor 1k checkpoint hashes match the historical report values. Additional checkpoint, prediction, manifest, config and local Qwen snapshot files have measured SHA-256 digests. The historical Qwen named-parameter digest has not yet been recomputed by loading the model.

The new adapter has matching state-dict keys and 3,139,066 parameters. A CPU synthetic-input comparison against the historical adapter source produced bit-identical outputs and identical temporal coordinates/validity. Saved 170-record predictions replay through the new canonical scorer and reproduce the stored aggregate. This does not establish Qwen embedding/logit/generation equivalence; `scripts/regression_compare.py` is prepared for that bounded GPU comparison and has not been run while all devices were busy.

New NPZ caches use the versioned `__metadata_json` schema. The legacy explicit-anchor flat NPZ format is available through an explicit manifest mode (`feature_cache_format: legacy_explicit_anchor_npz`) that also requires `feature_version`, `feature_context_scope: crop_local`, and crop duration. It refuses full-recording context. Legacy caches omit masks, so their historical Subgrid rows are treated as valid exactly as the old crop-cache writer stored them; the feature version is recorded and never inferred from the filename.

The model loader expects the audited Qwen3.5-9B revision and pinned Explore This checkout. A checkpoint must additionally identify V1/V2 feature mapping, Grid/Subgrid coordinates, crop-local/full-context input layout, semantic mode, timestamp formatting, dtype, and Qwen vocabulary/template. Checkpoints without optimizer, scheduler, sampler, and RNG state support inference but not exact resumption.
