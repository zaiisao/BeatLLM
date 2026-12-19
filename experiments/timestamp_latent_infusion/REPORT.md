# BeatLLM — Masked Timestamp Musical Latent Infusion

**Date:** 2026-12-19  
**Branch:** `research/timestamp-latent-infusion` (branched from `research/question-conditioned-retrieval` `d6b8def`)  
**Base checkpoint:** O2-250 (`step-000250.pt`, SHA-256 `36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`)  
**Outcome:** **Negative — "Numerical grounding preserved, but musical information inaccessible."** Removing the separate musical token and infusing contextualized adapter latents into the `3,072` pruned dimensions of `shared_k1024` (`Arm C`) preserves numerical grounding on timestamp-only probes (`0.833`) and improves efficiency (`+48%` training throughput, `-16.2%` input tokens on `relational`), but collapses rhythmic QA (`relational w50 = 0.1117` vs `0.5133` for `Arm A`; `dev_5s/10s beat_f50 = 0.000` vs `0.650/0.647`). By contrast, `Arm B` (retaining the separate musical token alongside `shared_k1024` timestamp masking) preserves performance (`relational w50 = 0.4950`, diff `-0.0183`, 95% CI `[-0.0530, +0.0168]`; `dev_10s beat_f50 = 0.651`), isolating the failure to removing the separate musical token rather than masking itself.

---

## 1. Mask Provenance & Architecture

* **Saved Pruning Mask:** `/home/sogang/jaehoon/BeatLLM/research/timestamp_pruning_20261215/timestamp_pruning_results_20261215/shared_k1024.pt`
  * **SHA-256:** `025e6f8c8f51...` (recorded in `phase1/mask_provenance.json`)
  * **Granularity & Cardinality:** `mode = "shared"`, shape `[1, 4096]`, `k = 1024` retained timestamp dimensions (`mask = 1`), `3072` removed dimensions (`1 - mask = 1`), with `norm = "match"` per-token L2 norm preservation.
* **Random Cardinality-Matched Mask (`Arm E`):** `[1, 4096]`, `k = 1024`, seed `20261219`.
* **Infusion Representation (`beatllm/representations/infusion.py`):**
  * Reuses `O2-250`'s existing `FullResolutionRhythmAdapter.output` (`256 -> 4096`, `3,139,066` total trainable parameters across all 5 arms).
  * For each 50 Hz frame `t` and every timestamp token `k` of `f"{t/50.0:.2f}:"`, `Arms C, D, E` construct:
    * **Arm C:** `norm_match(mask_learned * e_ts) + (1 - mask_learned) * (0.0032 * frame_latent[t])` (no separate musical token).
    * **Arm D:** `e_ts + 0.0032 * frame_latent[t]` (no separate musical token).
    * **Arm E:** `norm_match(mask_random * e_ts) + (1 - mask_random) * (0.0032 * frame_latent[t])` (no separate musical token).

---

## 2. Phase I — Frozen-Checkpoint Interference Diagnostic

* **Natural Scale Mismatch:** Unscaled `O2-250` `frame_latents` have **78.23×** higher RMS than native timestamp embeddings. We therefore calibrated `residual_scale = 0.0032` (`~0.205–0.236×` timestamp RMS) for Phase II.
* **Timestamp-Only Probes (`60` unseen probes: `scalar`, `point`, `compare`, `list`):**
  * `original`: `0.750` (`scalar=0.450`, `point=1.000`, `cmp=0.800`, `list=0.900`)
  * `learned_masked` (`shared_k1024`): `0.817` (`0.700 / 1.000 / 0.800 / 0.800`)
  * `random_masked` (`k=1024`): `0.267` (`0.250 / 0.133 / 0.600 / 0.000`)
  * `learned_noise` (`0.01 / 0.05 / 0.10 / 0.25 / 0.50 / 1.00` RMS): `0.833 / 0.817 / 0.817 / 0.767 / 0.717 / 0.317`
  * `random_noise` (`0.01 / 0.05 / 0.10 / 0.25 / 0.50 / 1.00` RMS): `0.267 / 0.267 / 0.183 / 0.183 / 0.133 / 0.117`
* **Rhythmic QA Subset (`6` 5s `joint_list` + `10` relational, retaining separate musical tokens):**
  * `original`: `beat_f50=0.644`, `db_f50=0.444`, `rel_w50=0.400`
  * `learned_masked`: `beat_f50=0.583`, `db_f50=0.389`, `rel_w50=0.200`
  * `learned_music` (`0.01 / 0.05 / 0.10 / 0.25 / 0.50 / 1.00`): `beat_f50 = 0.583 / 0.583 / 0.583 / 0.297 / 0.000 / 0.000`
  * `learned_shuffled` (`0.01 / 0.05 / 0.10 / 0.25 / 0.50 / 1.00`): `beat_f50 = 0.583 / 0.583 / 0.666 / 0.297 / 0.000 / 0.000`
  * `random_masked` / `random_noise` / `random_music`: `0.000` across all ratios.
* **Early Qwen Hidden-State Drift (`4` crops, Layers 0–1):**
  * `learned_masked`: `L0_cos=0.9921` (`relL2=0.1358`), `L1_cos=0.9868` (`relL2=0.1967`)
  * `learned_music_0.10`: `L0_cos=0.9921` (`relL2=0.1341`), `L1_cos=0.9867` (`relL2=0.1964`)
  * `learned_music_0.25`: `L0_cos=0.9916` (`relL2=0.1339`), `L1_cos=0.9859` (`relL2=0.1981`)
  * `random_music_0.10`: `L0_cos=0.9868` (`relL2=0.1804`), `L1_cos=0.9742` (`relL2=0.2430`)

---

## 3. Phase II — Training & Diagnostics (`250` Updates)

All 5 arms were trained from `O2-250` on `train_250.jsonl` (`3,139,066` trainable parameters, `lr=2e-5`, `warmup=25`, cosine decay, seed `20261218`). Per the stopping criterion, training was halted after `250` updates because all fused arms (`C, D, E`) failed completely.

| Arm | Config | Loss (`first25 → last25`) | Throughput (`upd/s`) | Peak Mem (GiB) | Mean Grad | `output` Proj Grad | `inj_rms / ts_rms` | Final CKPT SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **A** | Original + Sep. Music | `0.4250 → 0.3937` | `0.166` | `23.64` | `14.73` | `11.99` | `0.000` | `8a51169b...` |
| **B** | Learned Mask + Sep. Music | `0.5497 → 0.4263` | `0.241` | `24.03` | `16.91` | `13.74` | `0.000` | `runs/arm_B/step-000250.pt` |
| **C** | Learned Mask + Infusion (Fused) | `1.2759 → 1.1468` | `0.246` | `23.22` | `1.80` | `1.43` | `0.205` | `e4d414fa...` |
| **D** | Additive Residual (Fused) | `1.2029 → 1.1729` | `0.281` | `22.83` | `1.33` | `1.03` | `0.236` | `a4bc07e5...` |
| **E** | Random Mask + Infusion (Fused) | `1.4012 → 1.1660` | `0.282` | `23.22` | `1.82` | `1.43` | `0.206` | `runs/arm_E/step-000250.pt` |

---

## 4. Evaluation Results

### Relational Timestamp Retrieval (`600` Questions) & Efficiency

| Arm | Overall w50 | Num w50 (514) | NONE Acc (86) | 5s | 10s | 20s | 30s | Held-out (200) | Mean Tokens | Prefill (ms) | Gen (ms) | E2E (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | **0.5133** | 0.4922 | 0.6395 | 0.560 | 0.547 | 0.473 | 0.473 | 0.490 | 5340 | 1091.9 | 1084.4 | 2182.4 |
| **B** | **0.4950** | 0.4825 | 0.5698 | 0.500 | 0.520 | 0.493 | 0.467 | 0.520 | 5340 | 1168.6 | 1165.7 | 2345.2 |
| **C** | **0.1117** | 0.0661 | 0.3837 | 0.133 | 0.107 | 0.080 | 0.127 | 0.125 | 4473 | 944.3 | 922.8 | 1874.5 |
| **D** | **0.1267** | 0.0681 | 0.4767 | 0.147 | 0.127 | 0.080 | 0.153 | 0.115 | 4473 | 915.5 | 921.9 | 1843.4 |
| **E** | **0.1283** | 0.0409 | 0.6512 | 0.173 | 0.127 | 0.107 | 0.107 | 0.125 | 4473 | 917.4 | 899.5 | 1824.3 |

### Standard Rhythmic QA (`dev_5s`, `dev_10s`, and `dev_20s/30s_sub60`)

| Panel | Arm | Beat F20/F50/F70 | DB F20/F50/F70 | Joint Beat/DB F50 | Tempo ±4% | BPB 1stNum | Valid | Tokens | E2E (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_5s` (279) | **A** | `0.601/0.650/0.664` | `0.481/0.529/0.542` | `0.647/0.526` | 0.113 | 0.571 | 0.892 | 1559 | 2980.2 |
| `dev_5s` (279) | **B** | `0.573/0.619/0.637` | `0.482/0.526/0.539` | `0.634/0.521` | 0.094 | 0.551 | 0.953 | 1559 | 2113.6 |
| `dev_5s` (279) | **C** | `0.000/0.000/0.000` | `0.034/0.034/0.034` | `0.000/0.034` | 0.038 | 0.714 | 0.824 | 1292 | 3042.4 |
| `dev_5s` (279) | **D** | `0.000/0.000/0.000` | `0.034/0.034/0.034` | `0.000/0.034` | 0.000 | 0.714 | 0.656 | 1292 | 5800.5 |
| `dev_5s` (279) | **E** | `0.000/0.000/0.000` | `0.034/0.034/0.034` | `0.000/0.034` | 0.038 | 0.714 | 0.824 | 1292 | 3055.5 |
| `dev_10s` (292) | **A** | `0.599/0.647/0.669` | `0.484/0.524/0.539` | `0.642/0.488` | 0.136 | 0.696 | 0.853 | 3075 | 4652.2 |
| `dev_10s` (292) | **B** | `0.583/0.651/0.676` | `0.487/0.532/0.540` | `0.641/0.494` | 0.153 | 0.768 | 0.921 | 3075 | 3677.6 |
| `dev_10s` (292) | **C** | `0.000/0.000/0.000` | `0.000/0.000/0.000` | `0.000/0.000` | 0.034 | 0.750 | 0.808 | 2542 | 3500.3 |
| `dev_10s` (292) | **D** | `0.000/0.000/0.000` | `0.000/0.000/0.000` | `0.000/0.000` | 0.000 | 0.750 | 0.606 | 2542 | 6620.1 |
| `dev_10s` (292) | **E** | `0.000/0.000/0.000` | `0.000/0.000/0.000` | `0.000/0.000` | 0.034 | 0.750 | 0.808 | 2542 | 3508.4 |
| `dev_20s_sub60` | **A / B / C** | `—/0.683/—` · `—/0.771/—` · `—/0.000/—` | `—/0.344/—` · `—/0.346/—` · `—/0.000/—` | — | — | — | — | 6605 / 6605 / 5542 | 5909 / 5816 / 4448 |
| `dev_30s_sub60` | **A / B / C** | `—/0.729/—` · `—/0.649/—` · `—/0.000/—` | `—/0.360/—` · `—/0.318/—` · `—/0.000/—` | — | — | — | — | 10137 / 10137 / 8542 | 8219 / 10053 / 4942 |

### Timestamp-Only Numerical Grounding Probes (Phase II, `60` Probes)

* `arm_A_no_infusion`: `0.750` (`scalar=0.450`, `point=1.000`, `compare=0.800`, `list=0.900`)
* `arm_B_no_infusion`: `0.817` (`0.700 / 1.000 / 0.800 / 0.800`)
* `arm_C_no_infusion` → `arm_C_with_infusion`: `0.817` → **`0.833`** (`0.750 / 1.000 / 0.867 / 0.700`)
* `arm_D_no_infusion` → `arm_D_with_infusion`: `0.750` → **`0.833`** (`0.700 / 1.000 / 0.800 / 0.900`)
* `arm_E_no_infusion` → `arm_E_with_infusion`: `0.267` → `0.417` (`0.450 / 0.333 / 0.733 / 0.000`)

### Recording-Clustered Paired Bootstrap (`10,000` Resamples)

| Contrast | `rel_w50` Diff (95% CI) | `dev5_beat_f50` Diff (95% CI) | `dev5_db_f50` Diff (95% CI) |
|---|---:|---:|---:|
| **B vs A** | `-0.0183` `[-0.0530, +0.0168]` | `-0.0310` `[-0.0729, +0.0091]` | `-0.0027` `[-0.0354, +0.0305]` |
| **C vs A** | `-0.4017` `[-0.4574, -0.3452]` | `-0.6498` `[-0.7222, -0.5753]` | `-0.4948` `[-0.6087, -0.3755]` |
| **C vs B** | `-0.3833` `[-0.4406, -0.3250]` | `-0.6188` `[-0.6870, -0.5498]` | `-0.4921` `[-0.6047, -0.3751]` |
| **C vs D** | `-0.0150` `[-0.0330, +0.0016]` | `+0.0000` `[+0.0000, +0.0000]` | `+0.0000` `[+0.0000, +0.0000]` |
| **C vs E** | `-0.0167` `[-0.0358, +0.0032]` | `+0.0000` `[+0.0000, +0.0000]` | `+0.0000` `[+0.0000, +0.0000]` |

---

## 5. Causal Controls (`Arm C`, First `150` Relational Rows)

| Control | Overall w50 | Numerical w50 | NONE Acc |
|---|---:|---:|---:|
| `actual` | `0.1333` | `0.0924` | `0.2903` |
| `zero_infusion` | `0.1667` | `0.0756` | `0.5161` |
| `donor` | `0.1267` | `0.0840` | `0.2903` |
| `shuffled` | `0.1333` | `0.0924` | `0.2903` |
| `no_timestamp` | `0.2000` | `0.0000` | `0.9677` |
| `wrong_positions` | `0.1333` | `0.0924` | `0.2903` |

`shuffled` and `wrong_positions` produce byte-identical accuracy (`0.1333`, `num=0.0924`) to `actual`, confirming that frozen Qwen is not reading the infused musical latents at all.

---

## 6. Answers to Scientific Decision Criteria

1. **Can masked timestamp dimensions carry musical information?** No — while the `3,072` pruned dimensions tolerate nonzero perturbations without breaking numerical grounding, frozen Qwen cannot extract musical events from them.
2. **Can frozen Qwen use that information without a separate musical token?** **No.** All fused arms (`C, D, E`) collapse to `0.000` Beat F50 and `0.11–0.13` relational accuracy.
3. **Does the learned mask outperform random dimension allocation?** **Yes for numerical grounding** (`0.817–0.833` vs `0.267–0.417` on timestamp probes), **no for musical transfer** (`C - E = -0.0167`, CI `[-0.0358, +0.0032]`).
4. **Does masked infusion outperform ordinary additive fusion?** **No** (`C - D = -0.0150`, CI `[-0.0330, +0.0016]`).
5. **Does fusion preserve numerical grounding?** **Yes** (`Arm C`: `0.833`, `Arm D`: `0.833` on timestamp probes) — this is an unambiguous case of **"Numerical grounding preserved, but musical information inaccessible."**
6. **Does fusion improve long-duration rhythmic reasoning?** **No** (`Arm C` `20–30s` relational `0.080 / 0.127` vs `Arm A` `0.473 / 0.473`).
7. **Does fusion offer a meaningful efficiency advantage?** Compute/token savings (`-16.2%` tokens, `+48–70%` training throughput, `-14–16%` e2e latency) are real, but cannot be used because rhythmic accuracy collapses completely.
