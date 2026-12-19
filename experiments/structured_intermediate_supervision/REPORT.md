# BeatLLM — Structured Intermediate Supervision Transfer Experiment

**Date:** 2026-12-20  
**Branch:** `research/structured-intermediate-supervision` (from `research/question-conditioned-retrieval` `d6b8def`)  
**Base checkpoint:** `O2-250` (`step-000250.pt`, SHA-256 `36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`)  
**Outcome:** **Negative for advantage over ordinary continuation (with strong preference for compact over full supervision).** While **Arm C** (compact local supervision) improves relational QA over `O2-250` by **`+7.17 pp`** (`0.5250` vs `0.4533`, 95% CI `[+0.0353, +0.1081]`), **Arm A** (ordinary continuation control) achieves **`+6.67 pp`** (`0.5200` vs `0.4533`, 95% CI `[+0.0362, +0.0964]`). Thus `Arm C − Arm A = +0.0050` (`[-0.0316, +0.0397]`) is not statistically distinguishable from ordinary continuation, and `Arm B` (full intermediate lists) is significantly **worse** than `Arm A` (`-0.0567`, `[-0.0992, -0.0101]`). All three continuation arms slightly degrade `dev_5s`/`dev_10s` Beat/Downbeat F50 relative to `O2-250`.

---

## 1. Consolidated Comparison Table

| System | `rel` w50 (600) | `rel` Num (514) | `rel` NONE (86) | `rel` Exact | `rel` 20s / 30s | `rel` Held-out | `rel` Valid | Gen Toks (`rel`) | Lat (`rel`) | Trunc (`rel`) | `dev_5s` Beat/DB F50 | `dev_10s` Beat/DB F50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **O2-250** | `0.4533` | `0.4533` | `0.4535` | `0.2833` | `0.467 / 0.427` | `0.475` | `1.0000` | `4.0` | `1.27 s` | `0.000` | **`0.668 / 0.573`** | **`0.699 / 0.582`** |
| **Arm A (direct)** | `0.5200` | **`0.4981`** | `0.6512` | `0.3217` | `0.493 / 0.480` | `0.475` | `0.9983` | `3.9` | `1.12 s` | `0.000` | `0.649 / 0.539` | `0.684 / 0.558` |
| **Arm B (struct)** | `0.4633` | `0.4708` | `0.4186` | `0.2767` | `0.427 / 0.427` | `0.475` | `0.9133` | `143.1` | `5.46 s` | `0.087` | `0.666 / 0.543` | `0.689 / 0.543` |
| **Arm B (direct)** | `0.4933` | `0.4786` | `0.5814` | `0.3083` | `0.493 / 0.460` | `0.495` | `0.9950` | `3.9` | `1.12 s` | `0.000` | — | — |
| **Arm C (struct)** | **`0.5250`** | `0.4922` | **`0.7209`** | **`0.3433`** | **`0.527 / 0.487`** | **`0.500`** | **`1.0000`** | `29.6` | `1.96 s` | `0.000` | `0.633 / 0.554` | `0.664 / 0.561` |
| **Arm C (direct)** | `0.4900` | `0.4747` | `0.5814` | `0.3000` | `0.467 / 0.473` | `0.490` | `0.9983` | `3.9` | `1.13 s` | `0.000` | — | — |

---

## 2. Training Summary & Loss Normalization (`250` Updates)

* **Loss normalization (fixed prior to training):** `loss = 0.5 * token_mean(interm) + 0.5 * token_mean(ans)` for structured relational examples in Arms B and C; `token_mean(ans)` for all other examples.
* **Parameter budget:** Identical `3,139,066` trainable adapter parameters across all arms (`Explore This` and `Qwen3.5-9B` frozen).

| Arm | Throughput (`upd/s`) | Peak Mem (GiB) | `avg50` Loss (`1–50 → 201–250`) | Checkpoint |
|---|---:|---:|---:|---|
| **Arm A** | `0.240` | `24.24` | `0.3684 → 0.3187` | `runs/arm_A/step-000250.pt` |
| **Arm B** | `0.179` | `24.98` | `0.2069 → 0.1908` | `runs/arm_B/step-000250.pt` |
| **Arm C** | `0.215` | `24.38` | `0.2304 → 0.2033` | `runs/arm_C/step-000250.pt` |

---

## 3. Recording-Clustered Paired Bootstrap (`relational` w50, `10,000` Resamples, `55` Recordings)

| Contrast | Diff (`X − Y`) | 95% Paired Bootstrap CI | Mean X | Mean Y |
|---|---:|---|---:|---:|
| **A vs O2-250** | **`+0.0667`** | `[+0.0362, +0.0964]` | `0.5200` | `0.4533` |
| **B_struct vs O2-250** | `+0.0100` | `[-0.0314, +0.0530]` | `0.4633` | `0.4533` |
| **C_struct vs O2-250** | **`+0.0717`** | `[+0.0353, +0.1081]` | `0.5250` | `0.4533` |
| **B_struct vs A** | **`-0.0567`** | `[-0.0992, -0.0101]` | `0.4633` | `0.5200` |
| **C_struct vs A** | **`+0.0050`** | `[-0.0316, +0.0397]` | `0.5250` | `0.5200` |
| **C_struct vs B_struct** | **`+0.0617`** | `[+0.0109, +0.1084]` | `0.5250` | `0.4633` |
| **C_direct vs O2-250** | **`+0.0367`** | `[+0.0019, +0.0710]` | `0.4900` | `0.4533` |
| **C_direct vs A** | `-0.0300` | `[-0.0623, +0.0016]` | `0.4900` | `0.5200` |

---

## 4. Explicit Answers to Section 11 Questions

1. **Did structured supervision improve actual continuous-input BeatLLM performance?** **No beyond ordinary continuation.** `Arm C` improves over `O2-250` (`+7.17 pp`), but `Arm A` gains nearly the same (`+6.67 pp`), leaving `C − A = +0.0050` (`[-0.0316, +0.0397]`).
2. **Did beat tracking improve?** **No.** On `dev_5s`/`dev_10s`, `O2-250` (`0.668 / 0.699`) outperforms `Arm A` (`0.649 / 0.684`), `Arm B` (`0.666 / 0.689`), and `Arm C` (`0.633 / 0.664`).
3. **Did downbeat tracking improve?** **No.** On `dev_5s`/`dev_10s`, `O2-250` (`0.573 / 0.582`) outperforms `Arm A` (`0.539 / 0.558`), `Arm B` (`0.543 / 0.543`), and `Arm C` (`0.554 / 0.561`).
4. **Did relational QA improve beyond ordinary continuation?** **No.** `C_struct − A = +0.0050` (`[-0.0316, +0.0397]`), and `B_struct − A = -0.0567` (`[-0.0992, -0.0101]`).
5. **Were improvements preserved on longer excerpts?** Relative to `O2-250`, `Arm C` improved `20s` (`0.467 → 0.527`) and `30s` (`0.427 → 0.487`), matching `Arm A` (`0.493 / 0.480`). `Arm B` did **not** (`0.427 / 0.427`, `8.7%` truncation).
6. **Did the model learn meaningful intermediate musical information?** **Partially in Arm C** (`NONE` accuracy rose to `0.7209` vs `0.6512` in `Arm A`, `strict_valid = 1.0000`, `0%` truncation), whereas `Arm B`'s full list format suffered `8.7%` truncation and lower accuracy (`0.4633`).
7. **Was compact supervision preferable to full intermediate supervision?** **Yes, decisively.** `C_struct − B_struct = +0.0617` (`[+0.0109, +0.1084]`), with **`4.8×` fewer tokens** (`29.6` vs `143.1`), **`2.8×` lower latency** (`1.96 s` vs `5.46 s`), and **`0%` truncation**.
8. **Is further training justified?** **No.** Per the stopping rules, training was stopped at `250` updates. Structured intermediate supervision via adapter-only continuation over frozen Qwen does not outperform ordinary continuation and slightly degrades core tracking.
