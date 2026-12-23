# BeatLLM backbone generalization and scaling

## Interim measurements

These are fixed development monitoring samples, not full-panel results. The complete matched comparison and all seven conclusions remain pending. See STATUS.json and EXECUTION.md for resource allocation and interruptions.

| Backbone | Updates | Joint questions | Beat F50 | Downbeat F50 | Strict validity |
|---|---:|---:|---:|---:|---:|
| qwen27 | 250 | 8 | 45.13 | 0.00 | 37.50 |
| qwen27 | 1000 | 8 | 46.59 | 15.13 | 87.50 |
| qwen27 | 2000 | 8 | 46.24 | 35.42 | 75.00 |
| qwen9 | 250 | 8 | 46.24 | 7.14 | 87.50 |

## Paired stage contrasts

Differences are percentage points, with recording bootstrap 95% intervals (20,000 draws). Small monitoring samples do not establish backbone superiority.

- qwen27_minus_qwen9_step250, canonical5_official_features|joint_list|beat50: -1.11 [-35.44, +33.07], n=8 recordings.
- qwen27_minus_qwen9_step250, canonical5_official_features|joint_list|downbeat50: -7.14 [-21.43, +0.00], n=8 recordings.
- qwen27_minus_qwen9_step250, matched30|joint_list|beat50: +8.05 [-6.40, +28.62], n=8 recordings.
- qwen27_minus_qwen9_step250, matched30|joint_list|downbeat50: +1.80 [+0.00, +4.26], n=8 recordings.
- qwen27_step1000_minus_historical_o2, canonical5_official_features|joint_list|beat50: -41.71 [-64.40, -18.43], n=8 recordings.
- qwen27_step1000_minus_historical_o2, canonical5_official_features|joint_list|downbeat50: -67.61 [-89.21, -44.32], n=8 recordings.
- qwen27_step1000_minus_historical_o2, matched30|joint_list|beat50: -25.27 [-40.42, -12.24], n=8 recordings.
- qwen27_step1000_minus_historical_o2, matched30|joint_list|downbeat50: -58.43 [-81.70, -33.33], n=8 recordings.
- qwen27_step1000_minus_qwen27_step250, canonical5_official_features|joint_list|beat50: +1.46 [-31.27, +32.77], n=8 recordings.
- qwen27_step1000_minus_qwen27_step250, canonical5_official_features|joint_list|downbeat50: +15.13 [+2.78, +32.69], n=8 recordings.
- qwen27_step1000_minus_qwen27_step250, matched30|joint_list|beat50: +17.89 [-1.33, +38.97], n=8 recordings.
- qwen27_step1000_minus_qwen27_step250, matched30|joint_list|downbeat50: +1.44 [-2.41, +5.83], n=8 recordings.
- qwen27_step2000_minus_historical_o2, canonical5_official_features|joint_list|beat50: -42.06 [-58.59, -24.36], n=8 recordings.
- qwen27_step2000_minus_historical_o2, canonical5_official_features|joint_list|downbeat50: -47.32 [-74.40, -22.92], n=8 recordings.
- qwen27_step2000_minus_historical_o2, matched30|joint_list|beat50: -32.86 [-51.84, -13.36], n=8 recordings.
- qwen27_step2000_minus_historical_o2, matched30|joint_list|downbeat50: -60.04 [-80.63, -37.94], n=8 recordings.
- qwen27_step2000_minus_qwen27_step1000, canonical5_official_features|joint_list|beat50: -0.36 [-29.80, +28.53], n=8 recordings.
- qwen27_step2000_minus_qwen27_step1000, canonical5_official_features|joint_list|downbeat50: +20.29 [-3.65, +48.44], n=8 recordings.
- qwen27_step2000_minus_qwen27_step1000, matched30|joint_list|beat50: -7.59 [-28.10, +11.12], n=8 recordings.
- qwen27_step2000_minus_qwen27_step1000, matched30|joint_list|downbeat50: -1.61 [-6.53, +3.37], n=8 recordings.
- qwen27_step250_minus_historical_o2, canonical5_official_features|joint_list|beat50: -43.17 [-61.26, -26.45], n=8 recordings.
- qwen27_step250_minus_historical_o2, canonical5_official_features|joint_list|downbeat50: -82.74 [-100.00, -64.88], n=8 recordings.
- qwen27_step250_minus_historical_o2, matched30|joint_list|beat50: -43.16 [-58.69, -26.96], n=8 recordings.
- qwen27_step250_minus_historical_o2, matched30|joint_list|downbeat50: -59.87 [-81.53, -37.02], n=8 recordings.
- qwen9_step250_minus_historical_o2, canonical5_official_features|joint_list|beat50: -42.06 [-60.09, -23.52], n=8 recordings.
- qwen9_step250_minus_historical_o2, canonical5_official_features|joint_list|downbeat50: -75.60 [-92.86, -55.95], n=8 recordings.
- qwen9_step250_minus_historical_o2, matched30|joint_list|beat50: -51.21 [-64.18, -36.92], n=8 recordings.
- qwen9_step250_minus_historical_o2, matched30|joint_list|downbeat50: -61.67 [-82.92, -38.33], n=8 recordings.

Full metrics, training costs and recommendations will be generated after all scheduled evaluations. See HISTORICAL_EVIDENCE.md, PROTOCOL.md, MODEL_INVENTORY.md and artifacts/ for provenance.
