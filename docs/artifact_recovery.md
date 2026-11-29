# Historical artifact recovery

Artifact discovery was repeated against the preserved experiment checkout and its configured cache/model locations, rather than treating the empty `checkpoints/` folder in the original audited copy as authoritative. The original checkout remains read-only; BeatLLM stores only paths, hashes, and small reports.

The historical root is `/data/ssd0/jaehoon/codex-home/Documents/Codex/2026-11-25/files-pasted-by-the-user-project`.

## Recovered inventory

The historical checkpoint tree contains 221 checkpoint-like files (about 12.45 GB), including Explore This folds 0–7, DeSTA V1/V2 adapter milestones, explicit-anchor pilot milestones, full-data fold-0 milestones through 3,000 updates, joint beat/downbeat milestones, and semantic/AlignBeat experiments. The historical feature cache tree contains 4,321 cache files; 1,159 are in the full-data fold-0 explicit-anchor cache. Development manifests, saved predictions, and reports are present. The local Qwen3.5-9B snapshot is `/data/ssd0/jaehoon/models/Qwen3.5-9B` (four safetensors shards; approximately 19 GB). No data or model files were copied into BeatLLM.

## Hash status

The manifest records recomputed SHA-256 values for the 1,000-update beat-only checkpoint, 10,000-presentation V2 checkpoint, Explore This fold-0 checkpoint, selected saved evaluation, development manifest, run configuration, and local Qwen snapshot files. Those three checkpoint hashes match the values recorded in the historical reports. The Qwen report's named-parameter digest is not equivalent to a file digest and remains unverified until a model-load digest comparison is run. The cited Qwen repository revision is report-derived; the local snapshot does not expose a matching commit hash in its config.

Other discovered checkpoint hashes are recorded in the manifest as measured but without a prior report value for comparison. Feature caches and large prediction collections are inventoried by location/count; individual cache hashes are not all enumerated.

## Missing and compatibility status

No primary checkpoint, local Qwen snapshot, full-data fold-0 manifest, or saved 170-record prediction file required for the selected baseline was missing at the recovered locations. The report-derived Qwen named-parameter digest remains unverified (it requires loading and hashing model parameters). The DeSTA 10k adapter predates explicit anchors and is not a substitute for the selected explicit-anchor checkpoint. Pilot, beat-only, joint beat/downbeat, and semantic-mixture adapters are distinct experimental states; their task/input layouts must be selected explicitly. Old V1 full-context feature caches cannot be silently treated as corrected crop-local V2 inputs. Exact per-checkpoint input compatibility is recorded in the historical registry and must be honored during reproduction.

## Explore This source

The pinned `external/explore-this` submodule and the historical `third_party/explore_this` checkout both resolve to `066c36ea8c82661b77938ee88e3e0a10070ce494`; the historical tree is clean and has the official upstream remote. No local modifications were found among its tracked files. Historical extraction hooks collect every Transformer block, pre-Grid normalized features, Grid intermediate layers and Subgrid intermediate outputs. The V2 adapter uses crop-local coordinates and nearest-time association; these are implemented in BeatLLM's integration layer. Checkpoint loading depends on the historical model's `model.` key prefix and extracted hyperparameters. See `checkpoint_compatibility.md` for input-layout caveats.

