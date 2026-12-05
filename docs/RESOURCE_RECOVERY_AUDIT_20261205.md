> **Historical artifact inventory as of 2026-12-05.** Later one-pass extractor and variable-duration checks are in [PUBLICATION_HANDOVER_20261206.md](PUBLICATION_HANDOVER_20261206.md). This cache inventory records available precomputed data, not current code support or longer-context predictive validation.

# Evaluation resource recovery audit — 2026-12-05

## Search scope and outcome

Inspected the authorized Fatcat research backups and migration manifests, original Fatcat BeatLLM workspaces, upstream Explore This preprocessing records, S3 migration archives and cache trees, and Terra research directories. No licensed eligible waveform collection or longer-context feature cache was located. The only discovered audio files were unrelated upstream/test fixtures and were excluded. S3 has an empty `external research artifact` directory. The 4,321 available Explore This cache NPZs are crop-local five-second examples; no 10/20/30-second features are available. The upstream preprocessing expects an external `audio_path.csv` and waveform directory, neither recovered. No audio transfer or preprocessing was attempted without authorized source assets.

Fatcat backup manifest: `external research artifact`; 129 files / 867,694,771 bytes, with regenerable activation feature caches and foundation-model weights explicitly excluded. It contains experiment outputs, not the missing eligible audio or independent manifests.

## C_001 recovered and rescored

C_001 update-500 output was recovered from Fatcat and verified against the fixed 170-crop development panel and original archived annotations. Prediction frames are 50Hz and were converted to microseconds; references remain original annotation seconds. Continuous-time one-to-one inclusive tolerances 20/50/70ms, recording macro and pooled micro, and 20,000 recording-cluster resamples (seed 20261205) are recorded in `results/recovered_fatcat/c001_dev/`. No checkpoint inference was needed to rescore; the recovered checkpoint is retained for provenance only. Historical integer-frame scores are not overwritten.

## Longer contexts

The frozen S1-6000 model’s reported predictive results use the 5-second development protocol. Later implementation verification exercised feature extraction and temporal assembly on 5-, 10-, 20-, and 30-second authorized crops. No predictive-quality result for longer contexts is claimed; variable-length training/generalization remains separate research. No retraining or model changes were made in this inventory audit.

## Independent evaluation

No previously designated independent or confirmation manifest was recovered in Fatcat/Terra project paths or S3. Only train/development manifests were present. No independent predictions or labels were opened. GTZAN remains excluded. Lawful next steps are limited to locating/obtaining an explicitly authorized independent split with documented license, recording-level provenance and annotation quality, proving disjointness against all train/development recordings, freezing/hashing its eligibility manifest under the already frozen protocol, and then generating predictions once. If no such data can be obtained, report independent evaluation unavailable; do not substitute development or confirmation data.

The Fatcat path searches covered `external research artifact`, `external research artifact`, `external research artifact`, `external research artifact`, and `external research artifact`, plus their migration/backup manifests. Terra was checked for the corresponding research workspace and data paths. No eligible ASAP, Ballroom, Candombe, or GuitarSet waveform audio, confirmation manifest, or independent manifest was found there. Audio-like files discovered were upstream/tutorial or test fixtures and were not used. The S3 feature cache at `external research artifact` contains 4,321 NPZ caches; the cache audit found the evaluated entries are crop-local 5-second features.

The preserved external-benchmark proposal is `research/proposals/E_002_external_benchmark_no_run.yaml` in the full S3 research snapshot; it records GTZAN exclusion, possible Ballroom overlap, and unresolved licensing/provenance as unresolved gates. No benchmark was run from that proposal.

## Addendum: external spectrogram archives recovered

The earlier waveform-only search was incomplete. Full-recording Beat This spectrogram bundles are present on the external drives:

- `external research artifact` contains the extracted NPZ bundles. `asap.npz` is 37,958,512,834 bytes; its duplicate at `external research artifact` has the same size and the checked crop matched exactly. Other bundles include Ballroom (5.7 GB), Candombe (2.4 GB), Filosax (4.7 GB), Groove MIDI (9.6 GB), Hainsworth (3.2 GB), Harmonix (55 GB), HJDB (3.2 GB), JAAH (6.7 GB), and RWC (16 GB). The already-extracted archives were read in place; nothing was downloaded or unpacked again.
- The public [Beat This spectrogram record](https://zenodo.org/records/13922116) specifies mono 22,050 Hz audio, 128 mel bands, 50 Hz hop rate, FFT 1,024, hop 441, Slaney mel scale, frame-length normalization, power 1, and `log1p(1000*x)` scaling. The record is CC BY 4.0. The pinned Explore This dataset loader consumes stored `[frames,128]` arrays directly, so waveform audio is not required to read or infer from these features.
- The matching annotation submodule is present at `external/beat-this-annotations` (commit `fd9fcc0896cb78730bae735102c8753ef3a3badd`). The checked annotation is `asap/annotations/beats/Bach_Fugue_bwv_862_Song04M.beats`, SHA-256 `c33222f47c61efceee823c2cff735a9792836605973714c89dc96e1aa1dfa366`.

### Five-second crop and feature-cache comparison

For the first fixed development row, ASAP recording `Bach_Fugue_bwv_862_Song04M`, the manifest says frame 6,865 (137.3 s), 5.0 s, 50 Hz. The full track is `(7,786,128)` float16; the direct slice is exactly `(250,128)` and matches the duplicate archive on disk1. Its values have mean 2.280326 and standard deviation 1.549576. Thus archive reading, crop-frame alignment, stored normalization, and input shape are established.

The saved five-second feature cache `78459639b59ff1d415240f79.npz` contains Transformer `(250,1024)`, Grid `(5,101)`, Subgrid `(10,536)`, 250/5/10 crop-relative coordinates, and a 250-frame native beat activation. The local S0 fold-0 reproduction at `external Explore This checkpoint` has SHA-256 `33d25dfa21b1ff7ae679d7d51d73f6b161be4cddc4ccd6fafaa638812e4fe833`; it loads under the pinned Explore This source commit `066c36ea8c82661b77938ee88e3e0a10070ce494`, but is not the author-released checkpoint cited by the historical reports.

A preliminary extraction using the local reproduction above did **not** numerically reproduce the saved cache. For fold 0, flattened Transformer correlation was 0.8753, mean absolute difference 4.4123, RMSE 13.1236 (fresh/cache standard deviations 25.1222/17.033); Grid correlation was 0.544, MAE 2.075, RMSE 7.92; valid Subgrid rows had correlation 0.811, MAE 0.222, RMSE 0.425. A 1-frame offset did not resolve the difference. This comparison showed that the independently trained local reproduction is not the cache-generating model; by itself it did not establish which checkpoint did generate the cache. The official-checkpoint analysis below resolves that provenance question.

### Longer context and independent-data implications

At the time of this preliminary note, the official checkpoint had not yet been recovered, so longer-context evaluation was deferred. The official-weight identity is now resolved as documented below, but no 10/20/30-second inference was run. The five-second comparison does not establish longer-context robustness.

The official 8-fold assignment files are available at the pinned annotation submodule. The official Explore This datamodule assigns the selected fold to validation and all other folds to training. Fold-0 sizes are HJDB 29/235, Hainsworth 28/222, Filosax 6/48, Groove MIDI 42/336, JAAH 15/113, Harmonix 114/911, and RWC 29/226 (validation/total). The selected `final_crossval ... fold0` encoder therefore has validation exposure to fold 0 across those candidate corpora; exact checkpoint selection history on those rows is not fully preserved. BeatLLM's final S1 training schedule contains only ASAP, Ballroom, Candombe, and GuitarSet (1,000 updates each in its 4,000-update continuation), but this alone does not make the other corpora independent of the encoder. No predictions or scores were generated on the candidate corpora. They are not eligible to be called an independent test set under the current protocol without resolving the upstream validation exposure, composition overlap, dataset permissions, and authorization. No newly designated independent evaluation set was opened.

Eligibility gate: these candidate corpora are not presently eligible as an
independent evaluation set for the complete system. Their upstream validation
exposure is known, while exact checkpoint-selection exposure is not; recording
and composition disjointness, permissions, and annotation quality also need
resolution. Do not generate predictions until a lawful set is explicitly
authorized and its eligibility manifest is frozen.

## Addendum: official fold-0 identity and S1 same-crop test (2026-12-05)

The cache-provenance conclusion above is superseded by this addendum. The
November 26–29 reports cite official Explore This fold-0 SHA-256
`fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc`. The
author-released checkpoint was recovered from the official share linked by the
pinned Explore This README and hashes exactly to that value. It is preserved
at `external research artifact`.
The separately trained local reproduction has SHA-256
`33d25dfa21b1ff7ae679d7d51d73f6b161be4cddc4ccd6fafaa638812e4fe833`; on the
checked crop its Transformer/Grid feature MAEs versus the historical cache are
4.412/2.075 (correlations .875/.544), compared with .000734/.000340
(correlations 1.000/.9999999) for the official checkpoint. The historical
cache is therefore consistent with official weights, not the local
reproduction. Its NPZ does not store the checkpoint hash, so this conclusion
comes from the report hash and numerical comparison. The migration manifest
has one extra trailing `7` after the official 64-character hash.

Fresh official V2 features were extracted on GPU 2 for the same 170 unique
five-second development crops, reading existing spectrogram archives and the
development manifest only. Existing development targets were used for scoring.
No waveform audio was processed, no spectrograms or annotations were
regenerated, and no confirmation, GTZAN, or independent examples were accessed.
The official extractor's 250-frame Subgrid sequence has a validity
mask selecting the same 10 timestamps as the historical cache. All 510 stream
time arrays matched exactly. After matching historical fp16 storage, element
MAE was `4.03e-5` Transformer, `7.36e-6` Grid, and `3.27e-6` selected Subgrid;
exact element equality was 93.40%, 97.999%, and 97.160%, respectively.

S1-6000 was evaluated without retraining on the same 829 task rows. The
checkpoint SHA-256 is
`56eede4d576e82fd23928a604c3eb9f1553d0b0742e7d21b79cac9d65d8b78b2`. Raw
predictions are `external research artifact`
(SHA-256 `9c59a67762f37a5147d29532ca3d13bef7299909b3640f0bfadd98e58755e28b`);
paired scores and 5,000 recording-cluster bootstrap results are in
`external research artifact`
(SHA-256 `2ec2c84472673f58ed1a9353b7850a6e66705a527d4e978a907e3a44f8733bb5`).
Normalized exact-answer QA accuracy changed .4013→.3981 on 319 rows (95% CI for paired change
[−.0186,+.0095]); task macro .4034→.4002. Overall tempo was unchanged at
.3067; beats-per-complete-bar changed .5000→.4936 (CI [−.0256,+.0128]).
Standalone beat F50 .7860→.7859, standalone downbeat F50 .6950→.6900
(CI [−.0110,−.0004]), joint beat F50 .8018→.8005 (CI [−.0108,+.0084]), and
joint downbeat F50 .6728→.6761 (CI [−.0071,+.0139]). Validity/EOS remained
98.91%, truncation 1.09%, and mean input length 1,558.80 tokens. Text output
was identical on 728/829 rows. These are historical integer-frame scores; no
new continuous-time evaluation or 10/20/30-second inference was performed.
The observed small changes reflect fresh-extraction numerical sensitivity,
not a different encoder checkpoint.

During a broad filename-only search for external annotation archives, GTZAN
`.beats` file paths and file sizes were incidentally listed by the filesystem
search. No GTZAN annotation contents, audio, features, labels, or predictions
were opened or used, and no GTZAN evaluation was performed. GTZAN remains
excluded; avoid broad searches that traverse its directory in future audits.
