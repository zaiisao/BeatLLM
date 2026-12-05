# Migration audit and implementation plan

Status: completed for accessible source, reports, manifests and metadata. The
existing experiment workspaces were treated as read-only; unavailable weights
are listed as unresolved rather than presumed present.

## Scope and locations inspected

Primary experiment workspace:

`/data/ssd0/jaehoon/codex-home/Documents/Codex/2026-11-25/files-pasted-by-the-user-project`

This workspace contains the current synthetic, Explore This, AlignBeat, explicit
anchor, beat-only, beat/downbeat, semantic-mixture, and rhythmic-reasoning
experiments; reports, scripts, manifests, local feature caches, and checkpoints
are kept there. It had extensive pre-existing Git changes at audit time (428
paths in the initial audit; live status is expected to change as research work
continues). No files there were edited by this migration. Its `src/` and
`scripts/` contain 143 Python files and 18,620 lines in total
(excluding vendored upstream code, virtual environments, generated artifacts,
and Python test files outside those directories). The experiment scripts alone
are 100+ files and are not a suitable library API.

The existing checkout has `third_party/explore_this` at upstream
`CPJKU/explore_this`, commit
`066c36ea8c82661b77938ee88e3e0a10070ce494`. The directory is a clean upstream
checkout. Its README describes it as a Beat This fork and documents differences
from Beat This. It is not a Git submodule in the old project; its origin remote
is `https://github.com/CPJKU/explore_this.git`.

The separate rhythm research workspace is `external research artifact` (also
visible at
`/data/ssd0/jaehoon/codex-home/worktrees/hierarchical-alignbeat-recovery/measure-this`).
It contains Measure This annotations, AlignBeat, hierarchical/C-new recovery
code, and reports. Its upstream annotation submodule is
`https://github.com/CPJKU/beat_this_annotations.git`, checked out at
`fd9fcc0896cb78730bae735102c8753ef3a3badd`. The copied Codex worktree has
unavailable external Git-worktree metadata, so Git operations are performed
against the original `external research artifact` checkout, read-only. Its
existing uncommitted AlignBeat and recovery files are preserved.

Other directories under `Documents/Codex/2026-11-25` are chat attachments or
saved workspaces. Their Git metadata is empty/unavailable and they do not expose
additional source history for this implementation. No confirmation or test
data were opened. The audit uses development reports/manifests and source code.

## Existing architecture and canonical source

The current functioning system is the V2 Explore This adapter with explicit
absolute-time anchors:

1. A frozen, fold-0 Explore This checkpoint receives a 128-bin, 50-Hz
   log-mel spectrogram.
2. Feature extraction captures Transformer streams, pre-Grid states, Grid
   evidence, and Subgrid state probabilities/hidden vectors.
3. A trainable three-stream contextual adapter projects Transformer, Grid,
   and Subgrid features to 256 dimensions, adds stream identity and sinusoidal
   time features, applies a 2-layer, 8-head Transformer, then projects to the
   frozen Qwen hidden width. The historical adapter has 3,139,066 trainable
   parameters.
4. In explicit-anchor experiments, native Qwen embeddings of excerpt-relative
   timestamp strings on the 50-Hz grid are interleaved chronologically with
   musical latent tokens. Qwen3.5-9B remains frozen; only the adapter is
   optimized. Beat, downbeat, or joint timestamp strings are generated with
   ordinary autoregressive cross-entropy and EOS supervision.

Canonical implementation references are
`src/musical_tokens/explore_this_interface.py` (upstream loading, stream
extraction, adapter and cache feature construction),
`src/musical_tokens/explore_this_interface_v2.py` (corrected joint-state
marginalization and derivative features),
`scripts/train_explicit_anchor_full_fold0.py` (fold-0 training/data/cache
protocol), and `scripts/train_explicit_anchor_joint_downbeat.py` (three task
families and exact target formats). The corresponding selected beat-only
checkpoint is
`checkpoints/explore_this_explicit_anchor_full_fold0_v1/updates-1000.pt`
(SHA-256 `96830f3d16db91c0ff82b03ea7c1add1e5e90d32ac17380b6719113480b39304`);
the initialization V2 adapter is
`checkpoints/explore_this_desta_v2/presentations-10000.pt` (SHA-256
`7892d4bdbebce66e449e27b884b16598e79b14e5018775e6870f3436c88f41a3`). The
frozen Explore This fold-0 weight hash used in the initial anchor pilot is
`fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc`.
The local Qwen checkpoint was Qwen3.5-9B; the cross-LLM audit records Hugging
Face revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Later reports may
refer to the same local path without recording its immutable revision, which
must be treated as a reproduction limitation until its model files are hashed.

The newest training continuation (beat-only 1,000-update continuation to 3,000)
and the joint beat/downbeat continuation are historical scientific results,
not presumed to be the best checkpoint for this software migration. The latter
starts from the selected 1k beat-only checkpoint, keeps the 3.14M adapter and
frozen backbones, and adds beat-only, downbeat-only, and joint text-generation
task mixtures. Readiness/progress must be checked from the associated report,
training log, config, and checkpoint presence before any claim of completion.

## Implementation lineage and known changes

| Lineage | Main code/artifacts | Finding and disposition |
|---|---|---|
| Synthetic numerical/temporal tasks | `src/musical_tokens/synthetic.py`, `scripts/train_temporal_vocabulary.py`, `scripts/train_event_communication.py`, `reports/stage2a_*`, `reports/tinyset_*` | Useful task/metric history and tokenizer tests; do not make the synthetic event encoder the core audio encoder. Keep as reproducible legacy experiments and a source of CPU fixtures. |
| Hierarchical temporal representations | tiny-set scripts/reports and temporally local resampling reports | Tiny memorization established feasibility but not generalization. Retain reports and recipes; omit abandoned architectures from core. |
| Semantic alignment/prototypes | `instructions.py`, teacher pipeline and semantic-mixture scripts/reports | Useful optional representation/task histories. Prototype and hand-constructed semantic conditions are not established superior systems. Preserve only exact supported compatibility logic, not all prototype sweeps. |
| DeSTA-inspired supervision | `teacher.py`, `teacher_pipeline.py`, instruction generation and audits | Teacher metadata/response cache is a separate data-preparation pathway. Student training inputs must exclude textual musical metadata. Keep task prompt/target templates and cache schemas; no external teacher call is needed by the core. |
| AlignBeat audio | `external research artifact`, `scripts/train_alignbeat_audio*`, `reports/alignbeat_*` | Separate representation family and negative/diagnostic results. Keep only a generic temporal feature interface in core; do not port AlignBeat itself. |
| Explore This × Qwen | `explore_this_interface.py`, V1/V2 interfaces, DeSTA reports | V1 decoded the 280-class joint state incorrectly when deriving beat marginals. V2 corrected rectangular joint indexing/marginalization and is canonical. Historical V1 cache/results remain compatibility-only. |
| Full-resolution explicit anchors | `scripts/train_explicit_anchor_full_fold0.py`, `run_explicit_anchor_musical_pilot.py` | Central successful approach. 5-second crops use 250 frame coordinates at 50 Hz and native textual timestamp embeddings; only adapter trains. Pilot crop code explicitly trims auxiliary streams to the crop. |
| Beat-only generation | full-fold scripts/reports | Best-established language-only beat baseline; exact manifests/checkpointing matter more than creating a second trainer. |
| Joint beat/downbeat | `scripts/train_explicit_anchor_joint_downbeat.py`, joint report/audit | Three autoregressive task families, same adapter; keep target schemas exact and assess annotation availability without conflating absent events with missing annotation. |
| Probabilistic semantic mixtures | `explore_this_interface_v2.py` and semantic reports | Optional: exact joint marginalization uses official rectangular order `(downbeat index * beat_space + beat index)`, then posterior marginals. Keep posterior calculations and token semantics as an optional representation, not default. |
| Counterfactual grounding | donor, balanced meter swap, time-only and component controls | Reusable evaluation controls. Keep raw predictions separate and require donor-target scoring, not just an output flip. |
| Precision/insertion diagnostics | timestamp encoding, pilot decline, native error reports | Preserve integer-frame metric fixtures, strict/recoverable parsing, duplicate policy, and explicit boundary conventions. |
| Coverage-first continuation | fold-0 run configs and continuation report | Preserve manifests and sampler exposure state; never treat sampled presentations as a full data pass. Its operational readiness is an artifact question, not a new training request. |

## Bugs, compatibility modes, and representation conventions

* **V1 joint posterior decoding defect:** a combined 280-state index was once
  interpreted as a single triangular state. V2 splits the rectangular index
  into beat and downbeat component indices before triangular decoding. V2 is
  canonical; old checkpoint reproduction must select its recorded V1 interface
  and must not silently use corrected features.
* **Grid/Subgrid temporal alignment:** V2 feature derivation aligns each Grid
  window center to the nearest valid Subgrid time. It must preserve source
  coordinates and validity masks, and must never shift one stream based on
  array index alone. Crop-relative paths must restrict feature extraction to
  the requested excerpt to avoid full-recording future-context leakage.
* **Timestamp anchors:** 50 Hz frame `i` is at `i / 50` seconds; event targets
  are excerpt-relative and quantized with nearest-frame rounding. Inputs carry
  frame coordinates only, not event labels. Timestamp token embeddings are
  native Qwen embeddings and must remain in chronological position relative to
  their associated latents.
* **Grid/Subgrid validity:** invalid Subgrid positions are masked; they are not
  zero-probability events. Sorting timestamps for recovered metric scoring is
  not the same as strict ordered-list validity.
* **EOS:** the supervised tokenizer EOS ID and generation stopping ID must
  match. Historical runs with a mismatched stop ID are not silently treated as
  equivalent.
* **Metrics:** strict and recoverable timestamp evaluation differ. Historical
  reports also distinguish native thresholded beat-mask decoding from the
  official structured decoder. Preserve integer-frame tolerance semantics and
  corpus/panel denominators.

## Data, cache, dependency, and path findings

The Beat This spectrogram archive supplies 128-bin, 50-Hz log-mel inputs. Main
fold-0 experiments support ASAP, Ballroom, Candombe, and GuitarSet; Beat This
annotations cover additional corpora through the official repository. Crop
manifests preserve recording id, fold/split, start frame, excerpt-relative
target times, and source provenance. Feature cache arrays include Transformer,
Grid, and Subgrid features plus their distinct time coordinates and validity
mask. Most caches use compressed NPZ; training paths write reduced precision
feature arrays. Cache schema must be explicit and versioned.

The source scripts contain many hardcoded paths under `/data/ssd0/jaehoon/`,
`external research artifact`, and local model mounts; these are migration inputs only. The
new package uses environment/config values for annotations, spectrograms,
weights, feature caches, model directories, and outputs. Experiment outputs and
large source datasets are never copied into Git.

Dependency pins observed in the historical project are Python 3.12.3,
PyTorch 2.11.0+cu128, Transformers 5.24.1, NumPy 2.5.4, PyYAML 6.0.2,
safetensors 0.8.0, Accelerate 1.16.0, and tokenizers 0.23.3. These pins are
recorded as historical environment evidence, not asserted to be universally
installable outside the CUDA host. The new dependency file will separate the
light CPU core from GPU/model optional dependencies.

## Checkpoint inventory and reproduction boundary

The old workspace has multiple families: synthetic event adapters, V1/V2
Explore This DeSTA checkpoints, explicit anchor pilots, full fold-0 beat-only
and continuation checkpoints, joint beat/downbeat checkpoints, and AlignBeat
pilots. The two adapter SHA-256 values above are documented by existing reports;
the new repository will generate a read-only external artifact manifest for
important paths and hashes. No large checkpoint will be copied.

Checkpoint compatibility requires architecture dimensions, representation
version, feature-cache schema, timestamp and tokenization rules, Qwen revision,
Explore This checkpoint hash, adapter key names, and any optimizer/scheduler
state. A model-only checkpoint can reproduce inference but not exact training
continuation. Missing historical optimizer, RNG, or sampler state will be
reported rather than fabricated.

## Completed migration plan

1. **Audit (this document):** identify canonical source, history, path/version
   evidence, checkpoints, known incompatibilities, and migration dispositions.
2. Initialize this separate local Git repository; pin official Explore This
   and Beat This annotation submodules to observed commits.
3. Implement a compact frozen-feature contract, V2 Explore This feature
   extractor integration, exact 3.14M multistream adapter, Qwen tokenizer/
   embedding adapter, and reusable explicit timestamp interleaver.
4. Implement portable manifest/annotation/crop/cache handling with external
   paths and deterministic corpus-aware sampling.
5. Add one task-format layer for beat, downbeat, joint, and the historically
   supported question tasks; implement shared loss/EOS and checkpoint routines.
6. Consolidate parsing/metrics/controls, with historical metric options named
   explicitly.
7. Add CPU synthetic tests for shape/parameter equivalence, frozen behavior,
   gradients, temporal order, crop coordinates, masks, parsing, matching,
   splitting, deterministic sampling, and checkpoint state.
8. Run CPU-only equivalence checks using existing checkpoint tensors and cached
   feature slices where possible. Then inspect GPUs and run only bounded
   inference regressions if a free device exists. Never train in this migration.
9. Add reproduction configs, checkpoint/artifact manifests, docs, tests and
   final migration report; commit the new repository in logical Git commits.

The new repository now contains the shared adapter/model, feature and annotation
interfaces, explicit-anchor and optional semantic components, task templates,
shared trainer/checkpoint code, evaluator/controls, command-line scripts, CPU
tests, reproduction configs and documentation. Its status and verification
limits are summarized in `migration_report.md`.

## Audit limitations to resolve in the migration report

* Existing reports do not record one consistent immutable revision for every
  local checkpoint/model file. Hash the local model/weights only when accessible
  without copying them; otherwise mark that provenance missing.
* The old experiment repository has extensive pre-existing worktree changes;
  establish that this migration did not alter them by hashing/timestamp checks
  against a baseline manifest of the files we read, where feasible.
* Do not claim full historical numerical equivalence until the legacy feature
  extraction and generation paths have been compared at intermediate tensors.
* Main fold manifests include GTZAN test references in the broader annotation
  repositories. The migration must whitelist fold-0 development/training rows
  and must not load GTZAN/test annotations.
