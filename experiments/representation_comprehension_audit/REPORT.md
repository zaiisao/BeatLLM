# BeatLLM — Explore This Representation Preservation and Comprehension Audit

**Date:** 2026-12-19  
**Branch:** `research/representation-comprehension-audit` (from `research/question-conditioned-retrieval` `d6b8def`)  
**Checkpoint:** Canonical `O2-250` (`step-000250.pt`, SHA-256 `36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`)  
**Model parameters modified:** None (Explore This, adapter, and Qwen3.5-9B completely frozen; only diagnostic probes trained).

---

## Central Answer

**Yes — frozen Qwen genuinely receives, routes, and causally utilizes rhythmic information from Explore This, primarily from the `Transformer` (and secondarily `Subgrid`) stream, while nearly ignoring `Grid`.**

1. **Temporal shift proof:** Circularly shifting all Explore This streams by `+0.50 s` drops unshifted Beat F50 from `0.703 → 0.212` while **shifted-target Beat F50 jumps to `0.634`**.
2. **Routing inside Qwen:** Timestamp tokens start with `0.000` downbeat F1 at input (`ts_R5`), then acquire `beat=0.393` and `db=0.146` by Layer 8 (`ts_R6`); linear beat recoverability actually *peaks* at middle Qwen Layer 16 (`R7 = 0.473`), and meter (`meter_bpb`) *peaks* at `R8 = 0.708` / `ts_R9 = 0.750`.
3. **Where the communication breaks down:**
   * **Stream utilization asymmetry:** `Transformer` is dominant, `Subgrid` contributes meaningfully to downbeats, and `Grid` is virtually unused (`donor_G` / `zero_G` leave performance essentially unchanged).
   * **Adapter compression:** Adapter contextualization + output projection halves effective rank (`R2: 26.5 → R4: 12.7`) and drives cosine anisotropy to `0.954`.
   * **Downstream transformation / reasoning:** Tempo and meter information *are* linearly recoverable inside late Qwen (`meter_bpb = 0.708–0.750`), showing that poor end-to-end meter/tempo QA originates primarily in **downstream reasoning / answer generation**, not complete loss of musical information.
   * **Individual vs joint consistency:** Beat agreement degrades from `0.904` (5s) to `0.676` (30s), and downbeat agreement is only `0.604–0.662`, even though `joint_list` maintains `1.000` downbeat-as-subset-of-beats consistency.

---

## 1. Representation-by-Task Probing Matrix (`P1` Linear, `PCA-64`)

*(Recording-disjoint split: `24` train crops / `24` dev crops; `1,012` total probe rows across `P1/P2/P3` and native/PCA-64 in `probe_results.csv`. Subdivision labels are unavailable in the manifests and excluded without fabrication.)*

| Representation | Beat F1 | Downbeat F1 | Joint Acc | Meter (BPB) Acc |
|---|---:|---:|---:|---:|
| **R0_T** (raw Transformer) | `0.400` | `0.172` | `0.511` | `0.583` |
| **R0_G** (raw Grid) | `0.235` | `0.069` | `0.438` | `0.542` |
| **R0_S** (raw Subgrid) | `0.239` | `0.111` | `0.385` | `0.667` |
| **R1_T** (proj Transformer) | `0.325` | `0.129` | `0.619` | `0.625` |
| **R1_G** (proj Grid) | `0.219` | `0.073` | `0.465` | `0.333` |
| **R1_S** (proj Subgrid) | `0.232` | `0.130` | `0.358` | `0.625` |
| **R2** (pre-context) | `0.331` | `0.142` | `0.620` | `0.583` |
| **R3_L0** (context layer 0) | `0.307` | `0.148` | `0.604` | `0.667` |
| **R3_L1** (context layer 1) | `0.269` | `0.109` | `0.665` | `0.625` |
| **R4** (final 4096-D music) | `0.356` | `0.144` | `0.597` | `0.583` |
| **R5** (Qwen input, L0) | `0.356` | `0.145` | `0.595` | `0.583` |
| **R6** (Qwen early, L8) | `0.400` | `0.154` | `0.681` | `0.625` |
| **R7** (Qwen mid, L16) | **`0.473`** | `0.166` | `0.650` | `0.625` |
| **R8** (Qwen late, L24) | `0.417` | `0.128` | `0.610` | **`0.708`** |
| **R9** (Qwen final, L32) | `0.318` | `0.165` | `0.591` | `0.625` |
| **ts_R5** (TS input, L0) | `0.232` | `0.000` | `0.869` | `0.667` |
| **ts_R6** (TS early, L8) | `0.393` | `0.146` | `0.679` | `0.500` |
| **ts_R7** (TS mid, L16) | `0.331` | `0.139` | `0.468` | `0.625` |
| **ts_R8** (TS late, L24) | `0.343` | `0.114` | `0.530` | `0.625` |
| **ts_R9** (TS final, L32) | `0.316` | `0.114` | `0.492` | **`0.750`** |
| `ctrl_random` | `0.201` | `0.063` | `0.600` | `0.500` |
| `ctrl_temporal_shuffled_R4` | `0.201` | `0.062` | `0.308` | `0.292` |

---

## 2. Stream-Specific Causal Interventions (`causal_intervention_results.csv`)

| Intervention | Beat F50 | Downbeat F50 | Relational w50 | Strict Valid | Notes |
|---|---:|---:|---:|---:|---|
| **`full`** | **`0.703`** | **`0.500`** | **`0.467`** | `1.000` | Baseline O2-250 |
| `zero_T` | `0.144` | `0.192` | `0.533` | `0.700` | Severe collapse |
| `mean_T` | `0.522` | `0.400` | `0.400` | `1.000` | Large drop |
| `donor_T` | `0.333` | `0.200` | `0.267` | `1.000` | Severe drop |
| `shuffle_T` | `0.185` | `0.050` | `0.200` | `1.000` | Near-total collapse |
| `zero_G` | `0.680` | `0.500` | `0.467` | `1.000` | Minimal impact |
| `mean_G` | `0.703` | `0.467` | `0.467` | `1.000` | Minimal impact |
| `donor_G` | `0.703` | `0.500` | `0.467` | `1.000` | Identical to `full` |
| `shuffle_G` | `0.703` | `0.525` | `0.467` | `1.000` | No drop |
| `zero_S` | `0.548` | `0.375` | `0.467` | `1.000` | Moderate drop |
| `mean_S` | `0.599` | `0.450` | `0.467` | `1.000` | Modest drop |
| `donor_S` | `0.535` | `0.350` | `0.400` | `1.000` | Moderate drop |
| `shuffle_S` | `0.599` | `0.250` | `0.467` | `1.000` | Halves DB F50 |
| **`shift_all_0.5s`** | `0.212` | `0.107` | `0.267` | `1.000` | **`shifted_beat_f50 = 0.634`** |
| `solo_T` | `0.548` | `0.315` | `0.467` | `1.000` | Best single stream |
| `solo_G` | `0.260` | `0.183` | `0.467` | `0.900` | Weak alone |
| `solo_S` | `0.132` | `0.192` | `0.533` | `0.500` | Weak alone |
| `pair_TG` | `0.548` | `0.375` | `0.467` | `1.000` | Missing Subgrid |
| `pair_TS` | `0.680` | `0.500` | `0.467` | `1.000` | Matches `full` |
| `pair_GS` | `0.144` | `0.192` | `0.533` | `0.700` | Missing Transformer |

---

## 3. Embedding Geometry & Scale Sweep (`embedding_geometry.json`, `scale_sweep_results.csv`)

* **Scale mismatch persists into middle Qwen layers, then converges:**
  * Input: `R4`/`R5` `RMS = 0.7663` (`L2 = 49.04`, `anisotropy = 0.954`) vs `tok_timestamp_emb` `RMS = 0.0102` (`L2 = 0.652`, `anisotropy = 0.507`).
  * Layer 8 (`R6` vs `ts_R6`): `1.2109` vs `0.2781` (`4.35×`).
  * Layer 16 (`R7` vs `ts_R7`): `0.9186` vs `0.4876` (`1.88×`).
  * Layer 24 (`R8` vs `ts_R8`): `1.1270` vs `1.1268` (`1.00×`, converged).
* **Scale sweep confirms `scale = 1.0` is optimal (not a simple scaling bug):**
  * `0.0 / 0.01 / 0.03`: `beat = 0.000 / 0.000 / 0.004`, `db = 0.100 / 0.100 / 0.200`.
  * `0.1 / 0.3 / 0.5`: `beat = 0.249 / 0.386 / 0.647`, `db = 0.089 / 0.221 / 0.430`.
  * **`1.0`:** `beat = 0.703`, `db = 0.500`, `rel = 0.467`, `valid = 1.000`.
  * `2.0 / 3.0`: `beat = 0.503 / 0.487`, `db = 0.167 / 0.100`.

---

## 4. Individual vs Joint Tracking Consistency (`individual_joint_consistency.json`)

| Duration | Beat Agreement F50 | Downbeat Agreement F50 | Joint DB ⊂ Beats Rate |
|---|---:|---:|---:|
| **5s** | `0.904` | `0.639` | `1.000` |
| **10s** | `0.864` | `0.662` | `1.000` |
| **20s** | `0.780` | `0.610` | `1.000` |
| **30s** | `0.676` | `0.604` | `1.000` |

*(Note: `matplotlib` was not installed in the `beatllm-extended-duration` conda environment, so PNG figures were omitted without modifying the environment; all structured data is preserved in CSV/JSON files.)*
