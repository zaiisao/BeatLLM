# Execution record

## 2026-12-23

- Created isolated worktree `/tmp/BeatLLM-beat-this-encoder-generalization` on branch `research/beat-this-encoder-generalization`, based on `48d0eaf` (`research/structured-intermediate-supervision`). The original checkout's unrelated changes were left untouched. Commits already present: `c344bcf` and `2068663`.
- Added frozen Beat This hidden (A) and hidden-plus-logits (B) adapters, feature extraction/training runners, and explicit timestamp integration. Fixed `BeatLLM.build_input` to obtain device context from the first feature stream so the Beat This stream names work.
- Audited upstream source at revision `b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c`. Verified checkpoint `/disk3/jaehoon/BeatLLM-migration/artifacts/explore_this_fold0.ckpt` is 81,054,590 bytes and SHA-256 `f5c6b6726179e20710e4be6a0fba4018f6cbc89f32f9c0dfd15072cb047578ad`. The truncated download under root `checkpoints/` is not used.
- In the existing `explore-this` environment (Torch 2.6.0 and upstream inference dependencies), the CPU synthetic alignment verifier passed: maximum native-logit absolute error 0.0, 250 frames at 50 Hz from 0.00 to 4.98 seconds. Full details are in `alignment_verification.json`.
- Copied current concurrent train and development manifests and hashes. Current train SHA-256 is `f07bd017cf0afbe5518ce845d7203551068e447a78cfaf5eaefd2a1a5bca7d19`; it contains 3,000 five-second local examples from parent excerpts of 5–30 seconds. The manifest/hash changed while the concurrent study was being revised; this worktree now follows its current protocol and runtime hash. An earlier Qwen9 attempt used the superseded `eb0a…` manifest and terminated on an existing-run conflict, so it is not a valid fresh control. The active Qwen27 run is also not the Qwen3.5-9B control.
- Copied the canonical 59-recording development panels at 5/10/20/30 seconds: 279/292/295/295 rows. `manifests/input_audit.json` confirms all 3,000 current training and 1,161 evaluation rows resolve to four local spectrogram archives; parent and local crop bounds and 128-bin shapes pass. The 242 unique training recordings are disjoint from all four evaluation panels.
- The current training manifest stores `start_frame` at the local window and `window_start_s` within its parent. Parent start is reconstructed as `start_frame - round(window_start_s * 50)`. This was cross-checked against the Explore This feature cache metadata for a long-parent example.
- Found the shared GPU lease at `/tmp/beatllm-gpu-leases/<GPU-UUID>.lock`. The Qwen27 job leases GPUs 0 and 2. After the user reported that GPUs 1 and 3 were free of VLLM, host `nvidia-smi` confirmed both were idle. A one-update fresh Explore This local-window preflight on GPU 1 completed with finite loss 1.9784 and gradient norm 29.54; peak allocated memory was 19.02 GiB. The user-authorized full queue is now running on GPU 1 under the shared lease, starting with Beat This feature extraction.
- Read the exact overnight report at `/tmp/beatllm-overnight-20261223-053250/experiments/overnight_rhythm_evidence/REPORT.md`. Existing Explore This 30-second beat/downbeat F50 results are 63.96/57.34 for fresh full O2, 68.95/57.88 for local re-encoding A, 72.04/68.71 for long encoder/local adapter B, 71.50/67.23 for full adapter C, and 75.99/65.93 for native Viterbi. They are context, not Beat This evidence. The context causal audit is at `/tmp/beatllm-context-causal-audit/research/context-length-causal-audit/`.
- `py_compile`, runner help parsing, manifest hashes and `git diff --check` passed. The one-update CUDA preflight and the full native Explore This all-task evaluation have also completed; neural adapter results are still pending.
- The workspace sandbox has no `/dev/nvidia*` device nodes; read-only escalated host `nvidia-smi` provides GPU state. The full queue runs in host-visible context and holds the GPU 1 shared lease. The first queue completed Beat This extraction for 3,000 training rows and 1,161 matched development rows, then began the fresh Explore This/A/B training sequence. The Explore This control is at 345/3,000 updates (latest row latency about 3.3 seconds; peak allocation 19.17 GiB). A full canonical task manifest with 2,056 deduplicated rows and 347 unique crop intervals is audited and committed. A separate CPU-only native Explore This Viterbi run has completed tracking plus deterministic event-list-derived QA for all rows.
- Verified the new parent-window slicing and `BeatLLM.build_input` interface with CPU-only tensor fixtures: both Beat This A and B assemble 250 aligned latents plus 250 timestamp anchors into `[1,503,16]` prompts. This tests the stream-key path and frame-count invariant, not model quality.

## Current gate

The checkpoint, source and native frame alignment are verified, and training/evaluation inputs are audited. Fresh Explore This completed 3,000 matched updates on CUDA and its final checkpoint is hash-verified. Beat This A training is active on the GPU 1 lease (567 updates at the latest observation); B training and neural evaluation remain pending. Full canonical inputs and native Explore This tracking/QA evidence are committed. All-task Beat This feature extraction and neural evaluation, inference configurations, representation probes, standalone/joint consistency, paired statistics and scientific conclusions remain outstanding.

## Full canonical queue

After the first matched training queue releases GPU 1, the second shared-lease queue runs `scripts/run_full_canonical_evaluation.py`. It extracts Beat This representations for all canonical crops, evaluates native Beat This, fresh full-context Explore This, Beat This A/B and the separate decoded-event-text Qwen baseline on the 2,056-row all-task panel, then evaluates Explore This and Beat This B/C/D local tracking windows. The local modes use 5-second windows with 4-second stride and midpoint ownership. Training/evaluation outputs and per-recording rows are kept in the `results/full_canonical/` bundle.

Reproduction command, after the initial matched training queue has completed:

```sh
/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python \
  /tmp/beatllm-llm-backbone-generalization/research/llm-backbone-generalization/lease.py \
  --gpus 1 --min-free-mib 40000 --wait -- \
  /home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python \
  scripts/run_full_canonical_evaluation.py
```

## Matched native decoder comparison

The native Beat This matched-panel outputs were decoded from cached fold-0 features with the Explore This Python environment (which includes the upstream Beat This `einops` dependency):

```sh
/home/sogang/mnt/db_1/anaconda3/envs/explore-this/bin/python scripts/evaluate_beat_this_full.py \
  --manifest cache/development_5s.beat_this.jsonl --arm native \
  --out research/beat_this_encoder_generalization/results/native_beat_this_matched/development_5s.native_beat_this.jsonl
```

Repeat for `10s`, `20s`, and `30s`. Recreate the paired recording bootstrap table with:

```sh
/home/sogang/mnt/db_1/anaconda3/envs/explore-this/bin/python scripts/compare_native_decoders.py \
  --beat-this-dir research/beat_this_encoder_generalization/results/native_beat_this_matched \
  --explore-this-dir research/beat_this_encoder_generalization/results/native_explore_this \
  --out research/beat_this_encoder_generalization/results/native_beat_this_matched/paired_vs_native_explore_this.json \
  --bootstrap-samples 20000
```

The comparison script requires the exact same 59 recording IDs at each duration and verifies all paired task/event metrics before writing the result. Re-running it reproduced all 48 committed contrasts exactly.

## Training curve and checkpoint ledger

Generate the current interim curve and checkpoint hashes (replace the run directory for each arm):

```sh
/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python scripts/summarize_training_curve.py \
  --run-dir runs/explore_this \
  --output research/beat_this_encoder_generalization/results/training_curves_interim.json \
  --target-updates 3000 --bin-size 100
```

### Local-window QA aggregation

The canonical runner now passes `--all-tasks` to each B/C/D local evaluator. Local feature manifests include the crop `start_frame`, allowing every QA row to resolve to the same one of 347 unique joint-list crop intervals. Event-list rows merge local predictions by midpoint ownership. Overall tempo is the median of local window estimates; complete-bar counts use stride-owned start-downbeat intervals; relational and beat-position questions route to the midpoint-owned window containing their query time. Query and generated timestamps are translated between crop-relative and window-relative coordinates. All row-level responses and window diagnostics are saved in the full-canonical output files.
