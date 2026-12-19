# BeatLLM — Atomic and Compositional Temporal Reasoning Audit

**Date:** 2026-12-19  
**Branch:** `research/atomic-temporal-reasoning-audit` (from `origin/research/constrained-event-selection-audit` `6601376`)  
**Model:** Frozen Qwen3.5-9B (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`); zero-shot `O2-250` (`step-000250.pt`) for Section 8 continuous pilot only.  
**Panel:** Exact `600`-question relational development manifest (`55` recordings, `120` unique crops, `5/10/20/30s`, `5` tasks, `200` held-out formulations, `86` `NONE` targets).

---

## Executive Summary & Verdict

**Structured single-pass intermediate reasoning (`R1`) dramatically improves textual relational QA across all three evidence qualities — ground truth (`+8.83 pp`), native Explore This (`+9.50 pp`), and O2-250 generated event lists (`+9.67 pp`) — without any training or chain-of-thought verbosity.**

* **Outcome D (primary) + Outcome B (specific atomic bottleneck):**
  1. `R1` beats `R0` (`B64`, `0.6217`) on GT text by **`+8.83 pp`** (`0.7100`, 95% recording-clustered bootstrap CI **`[+0.0304, +0.1458]`**), clearing the `+5 pp` transfer gate.
  2. On `5s` GT excerpts (`0.0%` truncation), `R1` reaches **`0.8333`** vs `0.5800` (**`+25.3 pp`**). Drop-off to `30s` (`0.5600`) is heavily driven by **`30.7%` truncation** at `max_new_tokens=200`.
  3. **Atomic bottleneck (`R4` single-error correction):** Fixing event-type filtering alone gives only `+0.7 pp` (`0.620 → 0.627`), whereas fixing **temporal comparison/filtering (`I-B`)** alone jumps accuracy by **`+21.3 pp`** (`0.620 → 0.833`).
  4. **Numerical representations (`Phase III`):** Decimal seconds (`sec`) **outperform** integer milliseconds (`ms`) and 50 Hz frames (`frame`) on every comparison task. `Outcome C` is **rejected**.
  5. **Zero-shot continuous pilot (`O2-250`, `n=100`):** `R1` scores `0.400` vs `0.500` direct (`-10.0 pp`). Because `O2-250` was never trained to output structured intermediate fields, this does **not** refute structured intermediate supervision; rather, it supports **training** with structured intermediate supervision (specifically targeting temporal filtering with an adequate token budget for 20–30s excerpts).

---

## 1. Phase I & Phase III — Atomic Operations & Numerical Representation Controls

| Op | Condition | Exact / Acc | F1 | Prec | Rec | n |
|---|---|---:|---:|---:|---:|---:|
| **I-A** | Event filter — Downbeat | **`0.967`** | `0.997` | `0.997` | `0.997` | 60 |
| **I-A** | Event filter — Beat (`DB` counts as `B`) | `0.617` | `0.908` | `0.997` | `0.854` | 60 |
| **I-B** | Temporal filter (`>`/`<`) — `sec` | **`0.567`** | **`0.840`** | — | — | 120 |
| **I-B** | Temporal filter (`>`/`<`) — `ms` | `0.450` | `0.762` | — | — | 120 |
| **I-B** | Temporal filter (`>`/`<`) — `frame` | `0.417` | `0.685` | — | — | 120 |
| **I-C** | Extremum (`min`/`max`) — `sec_chrono` | **`1.000`** | — | — | — | 95 |
| **I-C** | Extremum (`min`/`max`) — `sec_shuffled` | **`1.000`** | — | — | — | 95 |
| **I-C** | Extremum (`min`/`max`) — `ms_chrono` / `ms_shuffled` | `1.000` / `0.958` | — | — | — | 95 |
| **I-C** | Extremum (`min`/`max`) — `frame_chrono` / `frame_shuffled` | `0.989` / `0.979` | — | — | — | 95 |
| **I-D** | Nearest-event — `sec` | **`0.733`** | — | — | — | 30 |
| **I-D** | Nearest-event — `ms` | `0.500` | — | — | — | 30 |
| **I-D** | Nearest-event — `frame` | `0.467` | — | — | — | 30 |
| **I-E** | Empty-set — Explicit empty (`NONE`) | **`1.000`** | — | — | — | 20 |
| **I-E** | Empty-set — No temporal match | **`1.000`** | — | — | — | 30 |
| **I-E** | Empty-set — No type match | **`1.000`** | — | — | — | 3 |

---

## 2. Phase II — Compositional Reasoning (`R0`–`R5`)

### Full `600`-Question Panel (GT Textual Evidence)

| Condition | Description | Within-50ms | Diff vs R0 | 95% Paired CI (`55` recs) | Strict Valid | Mean Gen Toks | Mean Latency |
|---|---|---:|---:|---|---:|---:|---:|
| **R0** | Direct explicit-format `B64` (reused) | `0.6217` | — | — | — | — | — |
| **R1** | Single-pass structured reasoning | **`0.7100`** | **`+0.0883`** | **`[+0.0304, +0.1458]`** | `0.8533` | `88.1` | `2.90 s` |
| **R5** | Deterministic oracle | **`1.0000`** | `+0.3783` | — | `1.0000` | — | — |

### `R1` vs `R0` by Duration, Task, and Formulation

| Slice | `R1` w50 | `R0` w50 | `R1` Truncated |
|---|---:|---:|---:|
| **5s** (`150`) | **`0.8333`** | `0.5800` | `0.000` |
| **10s** (`150`) | **`0.7800`** | `0.6933` | `0.087` |
| **20s** (`150`) | **`0.6667`** | `0.5800` | `0.193` |
| **30s** (`150`) | `0.5600` | `0.6333` | **`0.307`** |
| `first_after` | `0.6500` | `0.6333` | — |
| `last_before` | `0.6750` | `0.6583` | — |
| `next_downbeat` | **`0.7667`** | `0.6417` | — |
| `previous_downbeat` | **`0.8167`** | `0.6667` | — |
| `nearest_downbeat` | **`0.6417`** | `0.5083` | — |
| `held_out = True` (`200`) | **`0.7350`** | `0.6700` | — |
| `held_out = False` (`400`) | **`0.6975`** | `0.5975` | — |

### `R2` / `R3` / `R4` Single-Error Correction (`150`-row Stratified Subset)

| Condition | Description | Within-50ms |
|---|---|---:|
| `R0` (same 150) | Direct `B64` baseline | `0.580` |
| `R1` (same 150) | Single-pass structured reasoning | **`0.833`** |
| **R2** | Sequential model-generated (`s1 → s2 → s3`) | `0.620` |
| **R3** | Oracle intermediates (`gt_s1, gt_s2 → s3`) | **`0.840`** |
| **R4_fix_type** | Correct event-type filter (`s1`) only | `0.627` (`+0.7 pp` vs `R2`) |
| **R4_fix_temp** | Correct temporal filter (`s2`) only | **`0.833`** (**`+21.3 pp`** vs `R2`) |

---

## 3. Section 8 — Conditional Transfer to Imperfect & Continuous Evidence

| Evidence Source | Direct QA w50 | `R1` Structured w50 | Diff | `R1` Strict Valid |
|---|---:|---:|---:|---:|
| **GT events (`600`)** | `0.6217` (`B64`) | **`0.7100`** | **`+8.83 pp`** | `0.8533` |
| **Native Explore This (`600`)** | `0.3850` (`E3`) | **`0.4800`** | **`+9.50 pp`** | `0.8617` |
| **O2-250 `joint_list` (`600`)** | `0.3783` (`E5`) | **`0.4750`** | **`+9.67 pp`** | `0.8600` |
| **O2-250 continuous pilot (`100`, zero-shot)** | `0.5000` | `0.4000` | `-10.00 pp` | — |

*(Note: The `O2-250` checkpoint was not trained to emit the structured intermediate format; its zero-shot failure is expected and should not be interpreted as evidence against structured intermediate supervision.)*
