# Beat This! source and representation audit

## Source and checkpoint provenance

- Official upstream source: `/home/sogang/jaehoon/beat_this`, revision `b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c`.
- Fold-0 registry identifies 81,054,590 bytes and SHA-256 `f5c6b6726179e20710e4be6a0fba4018f6cbc89f32f9c0dfd15072cb047578ad`.
- The verified checkpoint is `/disk3/jaehoon/BeatLLM-migration/artifacts/explore_this_fold0.ckpt`, with the exact registered size/hash. An attempted download in this worktree is truncated (22,364,736 bytes, SHA-256 `cdbe60e3de50a672717d07bb0ab0fd8b9250e0f5544e28574a0ad19b1b7469d5`) and is not used.
- The verified checkpoint loaded in the existing `explore-this` environment. Hyperparameters report 6 layers, width 512, 50 Hz, 128 mel bins, fold 0, and no DBN in the checkpoint. The upstream launch script saves the last checkpoint without a validation monitor; fold-0 validation does not select the checkpoint by best validation score.

## Architecture and extraction points

`BeatThis` contains a mel convolutional frontend, frequency reduction blocks, six RoFormer transformer layers at width 512, and a native `SumHead` that emits beat and downbeat logits. The forward path is `frontend -> transformer_blocks -> task_heads`. Representation A uses the final 512-wide contextual state. Representation B adds the two continuous raw logits. Both sources are frozen. No decoded event list enters either continuous representation. C remains deferred until A/B evidence or layer diagnostics justify it.

RoFormer attention contextualizes the whole supplied excerpt. The convolutional time kernels use padding; upstream `split_predict_aggregate` pads six spectrogram frames at each chunk edge and removes six predictions at either side. The extractor uses this boundary policy. It retains only native frame positions inside the crop, with coordinate `i/50` seconds, and drops an endpoint position exactly at the crop duration. No interpolation is used.

## Preprocessing and temporal verification

Official `LogMelSpect` defaults are 22,050 Hz, FFT 1,024, hop 441, 128 mel bins, frame-length normalization, power 1 and log1p multiplier 1,000. Upstream frame conversion is `frame / 50` seconds.

The CPU verifier used the exact pinned source and verified checkpoint with a deterministic synthetic five-second signal. The upstream and exposed continuous logits had maximum absolute error 0.0. The spectrogram had shape `[251,128]`; the exposed hidden and logits had 250 aligned frames, coordinates 0.00 through 4.98 seconds. Full result: `alignment_verification.json`.

## Native decoder

Official `Postprocessor(type="minimal")` applies max pooling over seven frames (±70 ms), thresholds logits above zero, deduplicates adjacent peaks, and moves each downbeat to a nearest beat. DBN postprocessing is a separate option. Native tracking baselines must invoke the official postprocessor and score decoded events. BeatLLM A/B use continuous hidden/logit evidence and explicit timestamps, not decoded timestamps as input text.

## Split and leakage audit

The official annotation submodule is pinned to `fd9fcc0896cb78730bae735102c8753ef3a3badd`. The metadata join in `manifests/fold_compatibility.json` maps all 170 canonical development recordings to fold 0 (56 ASAP, 86 Ballroom, 5 Candombe, 23 GuitarSet). Those rows are disjoint from the 1,202-recording BeatLLM training pool. The current matched adapter-training manifest contains 242 unique recordings and has zero overlap with each 59-recording evaluation panel. This supports training-recording exclusion for the primary development results; repeated development evaluation is still development evidence, not an independent test.

## Spectrogram inputs

All four required local corpora are present under `/disk4/jaehoon_beat_this_spectrograms/spectrograms/`. `manifests/input_audit.json` records actual archive key resolution, parent crop bounds, local window extents and 128-bin shape for all 3,000 current training rows and 1,161 canonical evaluation rows. In the current derived training manifest, `start_frame` identifies the local five-second window, while `window_start_s` is its offset in the parent excerpt; extraction reconstructs parent start as `start_frame - round(window_start_s * 50)`. The concurrent Explore This cache metadata confirmed this convention.

## Remaining checks

The exact checkpoint/source and native alignment are verified. The GPU feature extractor has not run, and A/B training, native Beat This! baselines, BeatLLM inference, QA/representation probes, paired statistics and the Qwen3.5-9B fresh Explore This control remain pending. Use the shared GPU lease and do not claim scientific results until those stages complete.
