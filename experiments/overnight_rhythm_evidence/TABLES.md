# Matched result tables

F scores are recording-macro percentages. Differences are percentage points with paired recording-bootstrap 95% intervals.

## Free generation

| Seconds | Path | Beat F20 / F50 / F70 | Downbeat F20 / F50 / F70 | Strict valid | EOS |
|---:|---|---|---|---:|---:|
| 5 | fresh | 58.22 / 67.46 / 67.89 | 49.24 / 58.01 / 59.14 | 100.00 | 100.00 |
| 10 | fresh | 58.65 / 69.91 / 71.29 | 46.95 / 57.50 / 58.17 | 100.00 | 100.00 |
| 10 | A_local | 58.39 / 67.21 / 68.47 | 47.88 / 54.74 / 55.34 | 100.00 | 100.00 |
| 10 | B | 60.82 / 70.09 / 71.35 | 50.83 / 59.95 / 60.82 | 100.00 | 100.00 |
| 20 | fresh | 55.08 / 67.61 / 69.12 | 45.90 / 55.49 / 56.08 | 94.92 | 100.00 |
| 20 | A_local | 59.58 / 68.66 / 69.85 | 49.24 / 55.49 / 56.49 | 98.31 | 100.00 |
| 20 | B | 60.70 / 70.29 / 71.87 | 55.03 / 63.16 / 63.98 | 100.00 | 100.00 |
| 30 | fresh | 50.79 / 63.96 / 65.95 | 46.33 / 57.34 / 59.18 | 86.44 | 98.31 |
| 30 | A_local | 59.02 / 68.95 / 70.53 | 50.21 / 57.88 / 58.65 | 98.31 | 100.00 |
| 30 | B | 61.05 / 72.04 / 73.25 | 59.58 / 68.71 / 69.65 | 96.61 | 100.00 |
| 30 | C | 60.34 / 71.50 / 73.03 | 58.34 / 67.23 / 68.52 | 98.31 | 100.00 |

### Paired F50 changes

| Seconds | Comparison | Beat | Downbeat |
|---:|---|---:|---:|
| 10 | B_minus_fresh | +0.17 [-2.64, +2.98] | +2.45 [-2.31, +7.30] |
| 10 | B_minus_A_local | +2.88 [+0.45, +5.41] | +5.21 [+0.83, +9.76] |
| 10 | A_local_minus_fresh | -2.70 [-5.85, +0.34] | -2.76 [-8.08, +2.49] |
| 10 | B_minus_native_viterbi | -1.88 [-5.33, +1.57] | +0.67 [-4.28, +5.68] |
| 20 | B_minus_fresh | +2.68 [-1.97, +7.74] | +7.67 [+2.73, +13.12] |
| 20 | B_minus_A_local | +1.63 [-0.63, +3.89] | +7.68 [+3.47, +11.91] |
| 20 | A_local_minus_fresh | +1.05 [-3.49, +5.91] | -0.00 [-6.63, +6.94] |
| 20 | B_minus_native_viterbi | -4.53 [-7.82, -1.41] | +0.74 [-3.38, +5.02] |
| 30 | B_minus_fresh | +8.09 [+2.71, +13.67] | +11.37 [+5.08, +17.70] |
| 30 | B_minus_A_local | +3.09 [+1.05, +5.14] | +10.83 [+6.81, +15.06] |
| 30 | C_minus_B | -0.54 [-1.23, +0.10] | -1.48 [-2.72, -0.31] |
| 30 | A_local_minus_fresh | +5.00 [-0.19, +10.46] | +0.54 [-5.66, +6.85] |
| 30 | B_minus_native_viterbi | -3.94 [-7.00, -1.03] | +2.78 [-1.13, +7.06] |

## Opening five seconds

| Path | Beat F50 | Downbeat F50 |
|---|---:|---:|
| A | 67.46 | 58.01 |
| B | 68.99 | 61.68 |
| C | 69.16 | 57.88 |
| D | 64.24 | 61.11 |
| NA | 66.29 | 54.04 |
| ND | 73.32 | 61.04 |

Common-reference comparison uses all 59 recordings. The two boundary discrepancies and short/long-reference sensitivities are saved separately.

- B_minus_A|common — beat +1.53 [-3.08, +6.10]; downbeat +3.68 [-3.92, +11.57].
- C_minus_B|common — beat +0.17 [-1.15, +1.66]; downbeat -3.80 [-7.50, -0.51].
- D_minus_C|common — beat -4.91 [-10.33, +0.33]; downbeat +3.23 [-4.34, +10.74].
- o2_minus_native_context_gain — beat -10.25 [-17.63, -3.24]; downbeat -3.91 [-13.64, +6.67].
- C with range instruction: beat 67.56, downbeat 50.52; change versus original -1.60 [-4.13, +0.68] / -7.36 [-14.30, -1.32].
- D with range instruction: beat 68.20, downbeat 59.85; change versus original +3.96 [-0.54, +8.60] / -1.26 [-8.00, +5.00].
- Range D minus C: beat +0.64 [-3.26, +4.73]; downbeat +9.32 [+3.55, +15.51].

## Fixed native skeleton, 30 seconds

| Timing source | Beat F20 / F50 / F70 | Downbeat F20 / F50 / F70 | Moved / total |
|---|---|---|---:|
| identity | 53.57 / 75.99 / 78.83 | 44.52 / 65.93 / 67.95 | 0 / 3396 |
| local_o2 | 63.27 / 76.13 / 78.71 | 55.88 / 66.12 / 68.21 | 1657 / 3396 |
| grid_dense | 54.46 / 76.14 / 78.77 | 45.49 / 65.97 / 67.77 | 317 / 3396 |
| subgrid_offsupport | 44.91 / 72.71 / 78.63 | 40.30 / 64.47 / 67.88 | 1321 / 3396 |
| subgrid_supported | 53.57 / 75.99 / 78.83 | 44.52 / 65.93 / 67.95 | 0 / 3396 |
| c001_dense | 71.13 / 77.59 / 78.74 | 62.07 / 67.17 / 68.14 | 2010 / 3396 |
| local_grid | 52.35 / 75.17 / 79.19 | 46.33 / 65.91 / 68.44 | 1589 / 3396 |
| local_subgrid_offsupport | 43.03 / 71.30 / 78.23 | 36.56 / 61.90 / 67.15 | 2119 / 3396 |
| local_subgrid_supported | 52.87 / 75.58 / 78.91 | 45.54 / 65.50 / 67.85 | 1163 / 3396 |
| local_c001 | 70.43 / 77.50 / 78.79 | 61.31 / 67.22 / 68.31 | 2049 / 3396 |

### Native-skeleton shift and permutation controls

| Source | Beat F20 / F50 | Downbeat F20 / F50 |
|---|---|---|
| identity | 53.57 / 75.99 | 44.52 / 65.93 |
| shift_-40 | 15.51 / 62.42 | 13.98 / 52.31 |
| shift_-20 | 43.11 / 74.41 | 35.72 / 63.98 |
| shift_+20 | 30.09 / 71.37 | 27.46 / 61.85 |
| shift_+40 | 9.11 / 50.41 | 9.09 / 43.28 |
| permutation_mean | 44.80 / 73.40 | 37.64 / 63.30 |
| full_o2 | 58.83 / 75.95 | 51.07 / 65.45 |

### Local O2 minus matched timing controls, F20

- local_grid: beat +10.92 [+8.64, +13.17]; downbeat +9.55 [+6.11, +13.18].
- local_subgrid_offsupport: beat +20.25 [+16.83, +23.60]; downbeat +19.32 [+14.81, +23.83].
- local_subgrid_supported: beat +10.40 [+8.02, +12.76]; downbeat +10.34 [+6.62, +14.28].
- local_c001: beat -7.16 [-9.07, -5.23]; downbeat -5.43 [-7.57, -3.38].
- grid_dense: beat +8.82 [+6.57, +11.10]; downbeat +10.39 [+7.26, +13.68].
- c001_dense: beat -7.86 [-9.71, -6.06]; downbeat -6.19 [-8.20, -4.30].

### O2 skeletons

| Skeleton | Source | Beat F20 / F50 | Downbeat F20 / F50 |
|---|---|---|---|
| joint | identity | 50.79 / 63.96 | 46.33 / 57.34 |
| joint | local_o2 | 54.17 / 64.08 | 50.06 / 57.49 |
| joint | local_grid | 43.63 / 64.30 | 39.34 / 58.14 |
| joint | local_subgrid_offsupport | 34.99 / 60.51 | 32.66 / 55.15 |
| joint | local_subgrid_supported | 44.88 / 63.65 | 39.93 / 57.37 |
| joint | local_c001 | 59.73 / 65.27 | 53.64 / 58.55 |
| combined | identity | 54.15 / 68.37 | 54.77 / 63.07 |
| combined | local_o2 | 57.98 / 68.75 | 55.08 / 63.15 |
| combined | local_grid | 46.27 / 68.89 | 43.10 / 62.36 |
| combined | local_subgrid_offsupport | 38.39 / 65.42 | 34.72 / 60.08 |
| combined | local_subgrid_supported | 48.18 / 68.50 | 45.48 / 62.33 |
| combined | local_c001 | 63.88 / 70.21 | 58.85 / 63.21 |

## Standalone versus joint, 30 seconds

| Path | Standalone beat / downbeat F50 | Joint beat / downbeat F50 | Agreement beat / downbeat F50 |
|---|---|---|---|
| full | 67.61 / 62.35 | 63.96 / 57.34 | 74.51 / 59.66 |
| B | 71.71 / 66.59 | 72.04 / 68.71 | 89.46 / 76.68 |

## Frozen probes, 24 train / 24 development crops

| Representation | Tempo MAE (BPM) | Meter accuracy / balanced | Position accuracy | Phase MAE (cycles) |
|---|---:|---|---:|---:|
| time | 49.79 | 83.33 / 33.33 | 31.20 | 0.231 |
| random | 51.66 | 75.00 / 30.00 | 22.87 | 0.253 |
| T | 34.37 | 66.67 / 26.67 | 38.14 | 0.205 |
| G | 33.47 | 62.50 / 25.00 | 29.43 | 0.253 |
| S | 40.55 | 75.00 / 61.67 | 37.75 | 0.173 |
| R2 | 32.82 | 70.83 / 60.00 | 36.41 | 0.201 |
| R4 | 31.60 | 66.67 / 58.33 | 33.07 | 0.213 |
| R4_shuffled | 38.47 | 75.00 / 30.00 | 24.71 | 0.248 |
| Q8 | 31.58 | 66.67 / 58.33 | 44.65 | 0.172 |
| Q16 | 31.56 | 62.50 / 56.67 | 50.21 | 0.155 |
| Q24 | 30.05 | 75.00 / 61.67 | 50.52 | 0.169 |
| Q32 | 31.54 | 75.00 / 61.67 | 46.86 | 0.170 |
| Q32A | 29.62 | 70.83 / 28.33 | — | — |

## Free QA

| Condition | N | Tempo within 0.51 BPM | Tempo MAE | Exact bar list | First / modal bar |
|---|---:|---:|---:|---:|---|
| actual | 24 | 12.50 | 23.81 | 4.17 | 54.17 / 54.17 |
| native_deterministic | 24 | 25.00 | 13.33 | 41.67 | 66.67 / 66.67 |
| o2_joint_deterministic | 24 | 25.00 | 9.32 | 37.50 | 41.67 / 41.67 |
| shuffle_subgrid | 12 | 25.00 | 20.30 | 0.00 | 83.33 / 83.33 |
| zero_music | 12 | 0.00 | 47.67 | 0.00 | 0.00 / 0.00 |
| synthetic_same | 11 | 27.27 | 18.37 | 0.00 | 81.82 / 81.82 |
| synthetic_different | 4 | 0.00 | 32.31 | 0.00 | 75.00 / 75.00 |
| different_full | 1 | 0.00 | 55.18 | 0.00 | 0.00 / 0.00 |
| different_marginal | 1 | 0.00 | 3.68 | 0.00 | 100.00 / 100.00 |
| same_marginal | 2 | 0.00 | 32.06 | 0.00 | 100.00 / 100.00 |

### Fixed-digit tasks

| Task | N | Free | Constrained | Native events | O2 events |
|---|---:|---:|---:|---:|---:|
| meter | 24 | 83.33 | 83.33 | 66.67 | 41.67 |
| position | 24 | 12.50 | 12.50 | 50.00 | 50.00 |
| change | 24 | 91.67 | 91.67 | 66.67 | 62.50 |

### Stream neutralization

| Zeroed stream | Tempo within 0.51 BPM | Bar modal |
|---|---:|---:|
| transformer | 0.00 | 33.33 |
| grid | 25.00 | 91.67 |
| subgrid | 8.33 | 33.33 |

## End-to-end cost

Two fixed 30s examples, batch size up to four, starting from stored spectrograms. Model loading excluded. GPU peak includes resident models.

| Path | Wall seconds | Input / output tokens | Peak allocated GiB |
|---|---:|---:|---:|
| D_full | 22.03 | 10150 / 544 | 20.18 |
| A_local | 12.00 | 11582 / 622 | 19.40 |
| B_local_adapter | 12.27 | 11584 / 650 | 19.41 |
| C_full_adapter | 12.07 | 11584 / 643 | 19.41 |
| B_standalone | 20.34 | 23177 / 721 | 19.50 |
| native_viterbi | 0.05 | 0 / 0 | 17.86 |
| native_plus_local_o2 | 12.06 | 11582 / 622 | 19.40 |
| native_plus_local_grid | 0.26 | 0 / 0 | 17.64 |
| native_plus_local_c001 | 0.36 | 0 / 0 | 17.64 |
