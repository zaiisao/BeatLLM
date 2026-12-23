# Beat This encoder comparison

Macro event scores are averaged over task rows. Paired intervals resample recording IDs after averaging repeated rows within recording. Timing MAE is computed over matched events.

| Duration | Arm | Task | Beat F50 | Downbeat F50 | QA accuracy | Strict valid rate | Mean latency (s) | Peak GPU memory (GiB) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 10s | Native Explore This Viterbi | beat_list | 72.0% | — | — | 100.0% | 0.01 | — |
| 10s | Native Explore This Viterbi | downbeat_list | — | 59.3% | — | 100.0% | 0.01 | — |
| 10s | Native Explore This Viterbi | joint_list | 72.0% | 59.3% | — | 100.0% | 0.01 | — |
| 20s | Native Explore This Viterbi | beat_list | 74.8% | — | — | 100.0% | 0.02 | — |
| 20s | Native Explore This Viterbi | downbeat_list | — | 62.4% | — | 100.0% | 0.02 | — |
| 20s | Native Explore This Viterbi | joint_list | 74.8% | 62.4% | — | 100.0% | 0.02 | — |
| 30s | Native Explore This Viterbi | beat_list | 76.0% | — | — | 100.0% | 0.03 | — |
| 30s | Native Explore This Viterbi | downbeat_list | — | 65.9% | — | 100.0% | 0.03 | — |
| 30s | Native Explore This Viterbi | joint_list | 76.0% | 65.9% | — | 100.0% | 0.03 | — |
| 5s | Native Explore This Viterbi | beat_list | 66.3% | — | — | 100.0% | 0.00 | — |
| 5s | Native Explore This Viterbi | downbeat_list | — | 54.0% | — | 100.0% | 0.00 | — |
| 5s | Native Explore This Viterbi | joint_list | 66.3% | 54.0% | — | 100.0% | 0.00 | — |
