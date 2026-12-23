# Publication tables

No empirical rows are populated. The following values are source/preflight facts, not experiment performance.

| Item | Provenance |
|---|---|
| Beat This! source revision | `b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c` |
| Encoder width / layers | 512 / 6 (checkpoint registry) |
| Native nominal temporal rate | 50 Hz (hop 441 at 22,050 Hz; native postprocessor divides indices by 50) |
| Native postprocessing | 7-frame local max, logit > 0, deduplicate, nearest-beat downbeat; optional DBN |
| Explore This canonical adapter | 3,139,066 trainable parameters (prior architecture report) |
| Beat This A adapter | 2,839,296 trainable parameters (verified CPU construction/forward) |
| Beat This B adapter | 2,839,812 trainable parameters (verified CPU construction/forward) |
| Adapter dimensions | 256 width, 8 heads, 2 layers; only input projection differs |
| Fold-0 expected checkpoint hash | `f5c6b6726179e20710e4be6a0fba4018f6cbc89f32f9c0dfd15072cb047578ad` |
| Fold-0 current local hash | Verified `f5c6b6726179e20710e4be6a0fba4018f6cbc89f32f9c0dfd15072cb047578ad` |
| GPU | Four RTX A6000; GPU 1 currently occupied by fresh Beat This A adapter training; GPU 0/2 concurrent Qwen27 workload untouched; GPU 3 verified idle by host-level query (16 MiB, 0%, only Xorg display processes, no compute process) |
| Models trained/evaluated | One-update CUDA preflight passed; fresh Explore This control completed 3,000 updates on CUDA; Beat This A training active at 567/3,000 updates; primary evaluations pending |

## Main comparison schema

| Encoder/condition | Duration | Beat F20/F50/F70 | Downbeat F20/F50/F70 | Joint F50 | Tempo acc. | Beats/bar acc. | Relational QA | Valid | Latency | Peak memory | Trainable params |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native Explore This | — | pending | pending | pending | n/a | n/a | n/a | n/a | pending | pending | 0 |
| Explore This + BeatLLM fresh | 5/10/20/30 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| Native Beat This! fold 0 | 5/10/20/30 | pending | pending | pending | n/a | n/a | n/a | n/a | pending | pending | 0 |
| Beat This! A hidden | 5/10/20/30 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| Beat This! B hidden + logits | 5/10/20/30 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| Qwen on decoded events text | 5/10/20/30 | copying only | copying only | n/a | pending | pending | pending | pending | pending | pending | 0 |

## Native Explore This baseline, F50

| Duration | Beat F50 | Downbeat F50 | Event examples | Mean decode latency (s) |
|---:|---:|---:|---:|---:|
| 5 s | 66.3% | 54.0% | 177 | 0.00 |
| 10 s | 72.0% | 59.3% | 177 | 0.01 |
| 20 s | 74.8% | 62.4% | 177 | 0.02 |
| 30 s | 76.0% | 65.9% | 177 | 0.03 |

These macro means include beat-only, downbeat-only and joint-task predictions. Per-recording scores and precision/recall/F20/F50/F70 are in `results/native_explore_this/summary.json` and its raw JSONL files.

## Full canonical development evaluation

| Duration | Recordings | Beat F50 | Downbeat F50 | Notes |
|---:|---:|---:|---:|---|
| 5 s | 170 | 80.3% | 68.7% | Full canonical short panel |
| 10 s | 59 | 72.0% | 59.3% | Canonical long panel |
| 20 s | 59 | 74.8% | 62.4% | Canonical long panel |
| 30 s | 59 | 76.0% | 65.9% | Canonical long panel |

Full task-level native Explore This results include deterministic QA derived from its decoded events. The 5-second cohort differs from the 10/20/30-second cohorts; consult the per-recording files before interpreting duration differences. See `results/native_explore_this_all_tasks/`.

## Native decoder tracking on matched 59-recording panels

Both native decoders use the same recordings at each duration (177 beat-only, downbeat-only and joint task rows). Scores are macro means over rows.

| Duration | Decoder | Beat F20 / F50 / F70 | Downbeat F20 / F50 / F70 | Mean latency (s) | Strict valid |
|---:|---|---:|---:|---:|---:|
| 5s | Explore This | 59.4% / 66.3% / 68.4% | 48.7% / 54.0% / 55.3% | 0.004 | 100.0% |
| 5s | Beat This | 62.8% / 75.6% / 78.3% | 49.0% / 59.4% / 59.4% | 0.018 | 100.0% |
| 10s | Explore This | 64.5% / 72.0% / 74.4% | 52.4% / 59.3% / 60.2% | 0.008 | 100.0% |
| 10s | Beat This | 68.2% / 80.7% / 82.5% | 58.5% / 66.3% / 67.9% | 0.019 | 100.0% |
| 20s | Explore This | 67.1% / 74.8% / 77.9% | 54.7% / 62.4% / 64.1% | 0.017 | 100.0% |
| 20s | Beat This | 69.9% / 82.5% / 84.6% | 61.7% / 68.9% / 70.6% | 0.021 | 100.0% |
| 30s | Explore This | 66.9% / 76.0% / 78.8% | 57.9% / 65.9% / 68.0% | 0.031 | 100.0% |
| 30s | Beat This | 69.3% / 82.2% / 84.6% | 62.9% / 70.4% / 72.0% | 0.025 | 100.0% |

Beat This minus Explore This paired per-recording intervals and wins/losses are in `results/native_beat_this_matched/paired_vs_native_explore_this.json`. These native decoder results do not answer the BeatLLM generalization or metrical QA questions.
