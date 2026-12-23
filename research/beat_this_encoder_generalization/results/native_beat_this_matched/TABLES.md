# Beat This encoder comparison

Macro event scores are averaged over task rows. Paired intervals resample recording IDs after averaging repeated rows within recording. Timing MAE is computed over matched events.

| Duration | Arm | Task | Beat F50 | Downbeat F50 | QA accuracy | Strict valid rate | Mean latency (s) | Peak GPU memory (GiB) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 10s | native | beat_list | 80.7% | — | — | 100.0% | 0.02 | — |
| 10s | native | downbeat_list | — | 66.3% | — | 100.0% | 0.02 | — |
| 10s | native | joint_list | 80.7% | 66.3% | — | 100.0% | 0.02 | — |
| 20s | native | beat_list | 82.5% | — | — | 100.0% | 0.02 | — |
| 20s | native | downbeat_list | — | 68.9% | — | 100.0% | 0.02 | — |
| 20s | native | joint_list | 82.5% | 68.9% | — | 100.0% | 0.02 | — |
| 30s | native | beat_list | 82.2% | — | — | 100.0% | 0.03 | — |
| 30s | native | downbeat_list | — | 70.4% | — | 100.0% | 0.03 | — |
| 30s | native | joint_list | 82.2% | 70.4% | — | 100.0% | 0.03 | — |
| 5s | native | beat_list | 75.6% | — | — | 100.0% | 0.02 | — |
| 5s | native | downbeat_list | — | 59.4% | — | 100.0% | 0.02 | — |
| 5s | native | joint_list | 75.6% | 59.4% | — | 100.0% | 0.02 | — |


## Native Beat This versus native Explore This on matched 59-recording panels

All four durations use the same 59 recordings and 177 task rows (beat-only, downbeat-only, joint). F50 values below are macro means over rows for each task. Paired intervals resample recording IDs after averaging within recording; positive differences favor Beat This.

| Duration | Task | Beat This beat F50 | Beat This downbeat F50 | Strict validity | Mean latency (s) |
|---:|---|---:|---:|---:|---:|
| 5s | beat_list | 75.6% | — | 100.0% | 0.018 |
| 5s | downbeat_list | — | 59.4% | 100.0% | 0.018 |
| 5s | joint_list | 75.6% | 59.4% | 100.0% | 0.018 |
| 10s | beat_list | 80.7% | — | 100.0% | 0.019 |
| 10s | downbeat_list | — | 66.3% | 100.0% | 0.019 |
| 10s | joint_list | 80.7% | 66.3% | 100.0% | 0.019 |
| 20s | beat_list | 82.5% | — | 100.0% | 0.021 |
| 20s | downbeat_list | — | 68.9% | 100.0% | 0.021 |
| 20s | joint_list | 82.5% | 68.9% | 100.0% | 0.021 |
| 30s | beat_list | 82.2% | — | 100.0% | 0.025 |
| 30s | downbeat_list | — | 70.4% | 100.0% | 0.025 |
| 30s | joint_list | 82.2% | 70.4% | 100.0% | 0.025 |

Paired native decoder differences at joint tracking F50:

| Duration | Event | Mean Beat This − Explore This | 95% recording-bootstrap CI | Improved / worsened / same |
|---:|---|---:|---:|---:|
| 5s | beat | +9.33 pp | [+3.69, +15.38] pp | 23 / 17 / 19 |
| 5s | downbeat | +5.33 pp | [-2.98, +13.91] pp | 21 / 24 / 14 |
| 10s | beat | +8.71 pp | [+4.85, +12.95] pp | 31 / 8 / 20 |
| 10s | downbeat | +7.03 pp | [+0.86, +13.22] pp | 29 / 14 / 16 |
| 20s | beat | +7.64 pp | [+4.63, +11.15] pp | 40 / 7 / 12 |
| 20s | downbeat | +6.44 pp | [-0.27, +13.43] pp | 28 / 22 / 9 |
| 30s | beat | +6.24 pp | [+3.48, +9.53] pp | 38 / 12 / 9 |
| 30s | downbeat | +4.49 pp | [-1.84, +10.96] pp | 29 / 22 / 8 |

These are native tracking comparisons only. They do not show that BeatLLM generalizes to Beat This, nor do they establish broader metrical QA advantages.
