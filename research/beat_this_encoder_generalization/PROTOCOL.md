# Matched protocol and gates

## Primary representations

- A: frozen final Beat This! transformer states (512 dimensions).
- B: the same states with the two frozen continuous native beat/downbeat raw logits concatenated at each native frame. The separate input projection changes by two columns; all other adapter dimensions and objectives are held fixed.
- C: deferred until A/B and layer diagnostics show a reason to combine intermediate layers.

The `BeatThisRhythmAdapter` uses the canonical 256-wide, 8-head, 2-layer transformer adapter and projects to the Qwen embedding width. Explicit timestamp tokens remain in `BeatLLM.build_input`; A/B do not expose decoded event lists. No Grid/Subgrid or fabricated metrical state is supplied. Qwen3.5-9B stays frozen.

## Training match

The primary training set and fresh Explore This control use the concurrent backbone study's current 3,000-row manifest in fixed row order. Every target excerpt is five seconds; rows may come from parent excerpts of 5, 10, 15, 20, 25 or 30 seconds, with `window_start_s` preserving the exact local window. The current train hash is `f07bd017cf0afbe5518ce845d7203551068e447a78cfaf5eaefd2a1a5bca7d19`; the development manifest hash is `9cb8aa9c79b675b51f0fb24ba5da596a33ec9d47bcdc8696d90a9d03ca8e353b`. Exact copies and the upstream hash record are in `manifests/`. The earlier 3,000-row six-duration train manifest (`eb0a…`) was superseded by the current protocol and is not used.

Follow the concurrent study schedule: seed 20261223; 3,000 single-example updates; ordinary response-token cross entropy; AdamW learning rate 2e-5, weight decay .01; gradient clipping 1; 75-step warmup then cosine decay; adapter width 256, 8 heads and 2 layers; frozen language model. Preserve identical prompts, targets, row order, effective batch and checkpoint-selection policy for A, B and fresh Explore This. Encode the parent excerpt once and slice the same five-second local training window for Beat This A/B, matching the current Explore This parent-encoded/local-window contract. The previously attempted Qwen3.5-9B run used the superseded manifest and ended on an existing-run conflict, so it is not reusable. The active Qwen3.8-27B run is not the control; this branch trains its own fresh Qwen3.5-9B control under the current manifest.

The evaluation uses the canonical 59-recording manifests at 5/10/20/30 seconds preserved in `manifests/`, with 279/292/295/295 task rows. The fold audit shows all 170 canonical development recordings in Beat This fold 0 and disjoint from 1,202 BeatLLM training recordings. The complete local NPZ spectrogram archives are mounted under `/disk4/jaehoon_beat_this_spectrograms/spectrograms/`; all 3,000 training and 1,161 evaluation crops have been checked for archive-key resolution, 128-bin shape, and valid bounds.

## Inference/evaluation

Run four arms at 5/10/20/30 seconds: full-context encoder plus full adapter and full Qwen generation; local 5-second encoding/adaptation/generation; full-context encoder plus local adaptation/generation; full-context encoder and adapter with local generation. For local windows, retain the successful five-second duration, one-second overlap, midpoint ownership and absolute coordinate reconstruction only after verifying all 50-Hz frame mappings. Encode the full context once where needed, then slice native frame indices for local adaptation. Do not interpolate.

Use the canonical development references only. Compare native Explore This, Explore This+BeatLLM, native Beat This!, A, B, and a separate frozen-Qwen decoded-event-text baseline with matched question prompts. Include deterministic event-derived answers where valid. Report F20/F50/F70, precision, recall, timing MAE, counts, tempo, meter, QA accuracy, validity, standalone/joint consistency, latency, peak memory and trainable parameters by recording. Use paired recording bootstrap intervals. No confirmation, independent test or GTZAN access.

## Admission gates

1. Verify checkpoint hash, source revision and evaluation-recording split non-exposure.
2. Verify native preprocessing/output frames and temporal map with upstream logits parity.
3. Resolve the concurrent-study GPU reservation through `/tmp/beatllm-gpu-leases/<GPU-UUID>.lock`; do not start until sufficient free memory and the flock permit admission.
4. Train the exact Qwen3.5-9B fresh Explore This arm under the current manifest. Do not use Qwen3.8-27B as the control.
5. Extract Beat This parent-context features and train/evaluate A/B under the shared lease.

Execution state and current counts are maintained in `STATUS.json`; this protocol records the fixed experimental method.

## Reproduction entry points

`scripts/extract_beat_this_features.py` extracts frozen Beat This parent-context hidden/logit caches and emits a provenance-bearing manifest. `scripts/train_explore_this_control.py` and `scripts/train_beat_this_adapter.py` implement the matched five-second local-window adapter training. `scripts/evaluate_explore_this_full.py` and `scripts/evaluate_beat_this_full.py` produce full-context learned predictions and the native Beat This tracking output. The authorized queue invokes them through the concurrent study's `lease.py` with a 40,000 MiB free-memory threshold and waits for admission. Outputs are kept under `/tmp/BeatLLM-beat-this-encoder-generalization/cache/` and `runs/`.

### Native Explore This decoder baseline

For the matched event panels, read the first 280 entries of the cached 536-D V2 Subgrid stream as native categorical probabilities (the remaining 256 entries are the hidden state), convert probabilities to log probabilities, and apply the checkpoint's official `BeatSubgrid` Viterbi decoder with transition probability 0.3. The implementation loads the verified `author_fold0.ckpt` architecture and records the cache hash in every output. A 30-second row was checked against the canonical native replay and matched beat/downbeat frames exactly. This is a tracking baseline; it is not a Qwen output and does not supply QA answers.

Standalone/joint consistency is scored from per-recording decoded lists. For each duration and arm, compare the standalone beat list with the joint-list beat events, and the standalone downbeat list with joint-list downbeats; report exact list agreement and F1 at 50 ms. The native Explore This deterministic decoder is expected to agree exactly because both outputs share its same decoded event sequence. Qwen conditions are independently generated and are evaluated by the same metric.

### Context-length configurations

Configuration A is the full-crop encoder, full-crop adapter and full Qwen generation path; it is evaluated over the all-task canonical manifest. Configurations B/C/D use five-second windows with a four-second stride and are evaluated over all canonical task families. For beat/downbeat/joint lists, overlap midpoint ownership determines the sole owner of each predicted event; local timestamps are reconstructed to global 50-Hz frame coordinates before scoring.

- B locally re-encodes each spectrogram window, applies the trained adapter to that window, and generates from that window.
- C slices full-crop encoder features, applies the adapter independently to each local slice, and generates from that slice.
- D applies the adapter once to the full-crop encoder features, slices the resulting full-context tokens, and generates locally.

For `overall_tempo`, each local window returns a tempo estimate and the crop answer is their median. For `beats_per_complete_bar`, local windows return counts for complete bars whose first downbeat falls in that window's stride interval `[start, start + 4s)`; counts are concatenated in time order. This stride ownership lets the next overlapping window observe a bar that crosses a previous window's boundary. Relational timestamps and beat-position questions are routed to the midpoint-owned window containing the query time, and query timestamps are converted to window-relative coordinates before generation. QA outputs are converted back to crop-relative time where applicable, then scored against the same canonical targets. Every window response, ownership interval, raw output, validity flag and latency is retained. These B/C/D QA measures therefore test the declared window-local aggregation policy, not a single full-crop generation.
