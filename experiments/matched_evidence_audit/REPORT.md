# BeatLLM — Matched Evidence and Reasoning Audit

**Date:** 2026-12-19  
**Branch:** `research/matched-evidence-audit` (from `research/question-conditioned-retrieval` `d6b8def`)  
**Base checkpoint:** O2-250 (`step-000250.pt`, SHA-256 `36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`)  
**Evaluation panel:** `experiments/qc_retrieval/manifests/eval_relational.jsonl` (`600` rows across `55` development recordings; `514` numerical targets, `86` `NONE` targets, `200` held-out question formulations; `120` unique crops).

---

## 1. Experimental Conditions & Sanity Check

All event lists (`gt`, `native` Explore This Viterbi, `o2` O2-250 `joint_list`) were extracted **once per unique crop** (`120` crops in `matched_crop_events.jsonl`) and matched across all `600` relational questions.

| ID | Evidence | Answering Mechanism | Output File |
|---|---|---|---|
| **E0** | Ground-truth events | Deterministic retrieval | `E0.jsonl` |
| **E1** | Ground-truth events | Frozen Qwen3.5-9B | `E1.jsonl` |
| **E2** | Explore This native Viterbi events | Deterministic retrieval | `E2.jsonl` |
| **E3** | Explore This native Viterbi events | Frozen Qwen3.5-9B | `E3.jsonl` |
| **E4** | O2-250 generated `joint_list` | Deterministic retrieval | `E4.jsonl` |
| **E5** | O2-250 generated `joint_list` | Frozen Qwen3.5-9B | `E5.jsonl` |
| **E6** | O2-250 continuous embeddings | Existing direct QA | `E6.jsonl` |
| **E7** | Local native Viterbi events (`±1s`, `±2s`, `±4s`) | Frozen Qwen3.5-9B | `E7_w{1,2,4}.jsonl` |
| **E8** | Local O2-250 continuous embeddings w/ original anchors (`±1s`, `±2s`, `±4s`) | Frozen Qwen3.5-9B | `E8_w{1,2,4}.jsonl` |

**E0 Sanity Check:** `E0` reproduced **600 / 600** manifest targets (`within_50ms = 1.0000`, `exact_match = 1.0000`, `0` mismatches).

---

## 2. Aggregate Metrics (All 600 Questions)

| Cond | Within-50ms | Numerical (n=514) | NONE (n=86) | Exact Acc | MAE (ms) | Invalid Overall | Invalid Non-NONE | Held-out (n=200) | Seen Form (n=400) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.0 | 0 (0.0%) | 0 (0.0%) | 1.0000 | 1.0000 |
| **E1** | **0.5567** | 0.5136 | 0.8140 | 0.5533 | 452.4 | 1 (0.2%) | 73 (14.2%) | 0.6650 | 0.5025 |
| **E2** | **0.6617** | 0.6420 | 0.7791 | 0.3283 | 339.6 | 0 (0.0%) | 9 (1.8%) | 0.6400 | 0.6725 |
| **E3** | **0.3850** | 0.3191 | 0.7791 | 0.2217 | 605.9 | 2 (0.3%) | 83 (16.1%) | 0.4550 | 0.3500 |
| **E4** | **0.6117** | 0.5837 | 0.7791 | 0.3733 | 602.1 | 0 (0.0%) | 39 (7.6%) | 0.6350 | 0.6000 |
| **E5** | **0.3783** | 0.3035 | 0.8256 | 0.2483 | 556.0 | 3 (0.5%) | 100 (19.5%) | 0.4700 | 0.3325 |
| **E6** | **0.4533** | 0.4533 | 0.4535 | 0.2833 | 511.1 | 0 (0.0%) | 11 (2.1%) | 0.4750 | 0.4425 |
| **E7_w1** | **0.3167** | 0.2198 | 0.8953 | 0.2033 | 616.9 | 0 (0.0%) | 312 (60.7%) | 0.3800 | 0.2850 |
| **E7_w2** | **0.3967** | 0.3288 | 0.8023 | 0.2300 | 536.8 | 2 (0.3%) | 155 (30.2%) | 0.4650 | 0.3625 |
| **E7_w4** | **0.4200** | 0.3677 | 0.7326 | 0.2333 | 599.3 | 2 (0.3%) | 84 (16.3%) | 0.4850 | 0.3875 |
| **E8_w1** | **0.4483** | 0.4805 | 0.2558 | 0.2650 | 421.6 | 0 (0.0%) | 2 (0.4%) | 0.4800 | 0.4325 |
| **E8_w2** | **0.4517** | 0.4747 | 0.3140 | 0.2750 | 436.3 | 1 (0.2%) | 3 (0.6%) | 0.4850 | 0.4350 |
| **E8_w4** | **0.4650** | 0.4650 | 0.4651 | 0.2983 | 490.5 | 0 (0.0%) | 6 (1.2%) | 0.4950 | 0.4500 |

*(Note: "Invalid Non-NONE" counts non-NONE-target questions where the model produced `NONE` or an unparseable response; "Invalid Overall" counts responses that failed `strict_valid`.)*

### Accuracy by Duration & Task (Within-50 ms)

| Cond | 5s (150) | 10s (150) | 20s (150) | 30s (150) | 20–30s (300) | `first_after` | `last_before` | `next_db` | `prev_db` | `nearest_db` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **E1** | 0.5333 | 0.5733 | 0.5867 | 0.5333 | 0.5600 | 0.5583 | 0.5667 | 0.5083 | 0.6750 | 0.4750 |
| **E2** | 0.6600 | 0.6733 | 0.6000 | 0.7133 | 0.6567 | 0.7917 | 0.7083 | 0.6083 | 0.6750 | 0.5250 |
| **E3** | 0.3933 | 0.3800 | 0.3600 | 0.4067 | 0.3833 | 0.4000 | 0.4083 | 0.3583 | 0.4833 | 0.2750 |
| **E4** | 0.6733 | 0.7000 | 0.5333 | 0.5400 | 0.5367 | 0.6833 | 0.6167 | 0.5917 | 0.6333 | 0.5333 |
| **E5** | 0.4067 | 0.4200 | 0.3733 | 0.3133 | 0.3433 | 0.3583 | 0.3833 | 0.4083 | 0.5083 | 0.2333 |
| **E6** | 0.4733 | 0.4467 | 0.4667 | 0.4267 | 0.4467 | 0.5917 | 0.4917 | 0.4083 | 0.3917 | 0.3833 |
| **E7_w1** | 0.3733 | 0.3667 | 0.2667 | 0.2600 | 0.2633 | 0.4333 | 0.3000 | 0.3333 | 0.3333 | 0.1833 |
| **E7_w2** | 0.4067 | 0.4467 | 0.3467 | 0.3867 | 0.3667 | 0.4583 | 0.4167 | 0.4750 | 0.4000 | 0.2333 |
| **E7_w4** | 0.4200 | 0.4333 | 0.3800 | 0.4467 | 0.4133 | 0.5083 | 0.4667 | 0.3500 | 0.5000 | 0.2750 |
| **E8_w1** | 0.4533 | 0.4667 | 0.4200 | 0.4533 | 0.4367 | 0.5500 | 0.5333 | 0.3917 | 0.3083 | 0.4583 |
| **E8_w2** | 0.4600 | 0.4800 | 0.4467 | 0.4200 | 0.4333 | 0.5500 | 0.4500 | 0.4333 | 0.4000 | 0.4250 |
| **E8_w4** | 0.4867 | 0.5133 | 0.4333 | 0.4267 | 0.4300 | 0.6250 | 0.5250 | 0.4333 | 0.3833 | 0.3583 |

---

## 3. Window Containment Analysis (E7 and E8)

Annotation-independent windows `[max(0, t_ref - w), min(dur, t_ref + w)]` were evaluated without inspecting the target answer:

| Cond | In-Window (n) | In-Window w50 | In-Window Num w50 | Out-of-Window (n) | Out-of-Window w50 | Out-of-Window `NONE` Pred Rate |
|---|---:|---:|---:|---:|---:|---:|
| **E7_w1** (`±1s`) | 506 | 0.3755 | 0.2690 | 94 | 0.0000 | 0.8085 (76/94) |
| **E7_w2** (`±2s`) | 577 | 0.4125 | 0.3442 | 23 | 0.0000 | 0.3913 (9/23) |
| **E7_w4** (`±4s`) | 598 | 0.4214 | 0.3691 | 2 | 0.0000 | 0.0000 (0/2) |
| **E8_w1** (`±1s`) | 506 | 0.5296 | 0.5857 | 94 | 0.0106 | 0.0000 (0/94) |
| **E8_w2** (`±2s`) | 577 | 0.4697 | 0.4969 | 23 | 0.0000 | 0.0000 (0/23) |
| **E8_w4** (`±4s`) | 598 | 0.4666 | 0.4668 | 2 | 0.0000 | 0.0000 (0/2) |

* On `±1s` (`E8_w1`), localizing continuous embeddings raises **in-window numerical accuracy** to `0.5857` (vs `0.4533` in `E6`), but `94/600` (`15.7%`) targets lie outside `±1s`, and `E8_w1` never outputs `NONE` for out-of-window targets (`0/94`) while dropping to `0.2558` on true `NONE` targets.
* On `±1s` (`E7_w1`), Qwen frequently outputs `NONE` when the event is absent from the window (`80.85%` on out-of-window targets, and `60.7%` invalid non-NONE overall), which is not a true `NONE` target.

---

## 4. Recording-Clustered Paired Bootstrap Comparisons

All intervals use `10,000` recording-clustered bootstrap resamples (`55` recordings, seed `20261218`). These differences are **paired contrasts**, not an additive decomposition of independent errors.

| Comparison | Interpretation | Mean X | Mean Y | Diff (X − Y) | 95% Paired Bootstrap CI |
|---|---|---:|---:|---:|---|
| **E0 − E1** | Reasoning errors given perfect GT events | 1.0000 | 0.5567 | **+0.4433** | `[+0.3962, +0.4912]` |
| **E0 − E2** | Native Viterbi event-decoding limitations | 1.0000 | 0.6617 | **+0.3383** | `[+0.2678, +0.4113]` |
| **E2 − E3** | Reasoning errors given native predictions | 0.6617 | 0.3850 | **+0.2767** | `[+0.2271, +0.3268]` |
| **E0 − E4** | O2-250 event-generation limitations | 1.0000 | 0.6117 | **+0.3883** | `[+0.3119, +0.4651]` |
| **E4 − E5** | Reasoning errors given O2-250 event lists | 0.6117 | 0.3783 | **+0.2333** | `[+0.1719, +0.2943]` |
| **E4 − E6** | Deterministic retrieval vs direct continuous QA | 0.6117 | 0.4533 | **+0.1583** | `[+0.1009, +0.2158]` |
| **E7_w1 − E3** | Local textual evidence (`±1s`) vs full native text | 0.3167 | 0.3850 | **-0.0683** | `[-0.1080, -0.0298]` |
| **E7_w2 − E3** | Local textual evidence (`±2s`) vs full native text | 0.3967 | 0.3850 | **+0.0117** | `[-0.0218, +0.0432]` |
| **E7_w4 − E3** | Local textual evidence (`±4s`) vs full native text | 0.4200 | 0.3850 | **+0.0350** | `[+0.0034, +0.0667]` |
| **E8_w1 − E6** | Local continuous evidence (`±1s`) vs full O2-250 | 0.4483 | 0.4533 | **-0.0050** | `[-0.0448, +0.0373]` |
| **E8_w2 − E6** | Local continuous evidence (`±2s`) vs full O2-250 | 0.4517 | 0.4533 | **-0.0017** | `[-0.0387, +0.0344]` |
| **E8_w4 − E6** | Local continuous evidence (`±4s`) vs full O2-250 | 0.4650 | 0.4533 | **+0.0117** | `[-0.0165, +0.0379]` |
| **E2 − E4** | Native Viterbi vs O2-250 `joint_list` (det retrieval) | 0.6617 | 0.6117 | **+0.0500** | `[+0.0049, +0.0966]` |

---

## 5. Per-Question Event Existence & Paired Contingency Tables

### All 600 Questions (`within_50ms`)

| Pair (X vs Y) | X=T, Y=T | X=T, Y=F | X=F, Y=T | X=F, Y=F |
|---|---:|---:|---:|---:|
| **E0 vs E1** | 334 | 266 | 0 | 0 |
| **E2 vs E3** | 211 | 186 | 20 | 183 |
| **E4 vs E5** | 201 | 166 | 26 | 207 |
| **E4 vs E6** | 220 | 147 | 52 | 181 |
| **E5 vs E6** | 136 | 91 | 136 | 237 |

### Numerical Targets (`n = 514`): Event Existence in Decoded List Within 50 ms vs Answering Mechanism

| Pair (X vs Y) | X=T, Y=T | X=T, Y=F | X=F, Y=T | X=F, Y=F |
|---|---:|---:|---:|---:|
| **Native exists@50ms vs E2 (Det)** | 330 | 38 | 0 | 146 |
| **Native exists@50ms vs E3 (Qwen)** | 163 | 205 | 1 | 145 |
| **Native exists@50ms vs E6 (Direct)** | 203 | 165 | 30 | 116 |
| **O2 exists@50ms vs E4 (Det)** | 300 | 31 | 0 | 183 |
| **O2 exists@50ms vs E5 (Qwen)** | 148 | 183 | 8 | 175 |
| **O2 exists@50ms vs E6 (Direct)** | 187 | 144 | **46** | 137 |

Key observations from the contingency tables:
1. **Event presence:** The correct numerical event exists within 50 ms in `368/514` (`71.6%`) of native Viterbi lists and `331/514` (`64.4%`) of O2-250 generated `joint_list`s.
2. **Deterministic retrieval vs Qwen:** When the event exists in the list, deterministic retrieval selects it `330/368` (`89.7%`, Native) and `300/331` (`90.6%`, O2-250), whereas frozen Qwen selects it only `163/368` (`44.3%`) and `148/331` (`44.7%`).
3. **Direct continuous QA (`E6`) vs decoded lists:** On **`46/514`** numerical questions (plus `3/86` `NONE` questions), `E6` answers **correctly** even though O2-250's own decoded `joint_list` **missed** the target event within 50 ms (and on `30/514` questions where even native Viterbi missed it). However, `E6` fails on `144` numerical questions where O2-250's `joint_list` *did* contain the target event.

---

## 6. Conclusions

1. **Improving musical representations — SUPPORTED (upstream ceiling):**  
   Even with exact deterministic retrieval, native Explore This Viterbi decoding (`E2`, `0.6617`) loses `33.83` pp relative to ground truth (`E0`, `1.0000`), and O2-250 `joint_list` (`E4`, `0.6117`) loses `38.83` pp, with downbeat tasks (`0.5250–0.6750`) lagging beat tasks (`0.7083–0.7917`). Better musical event representations are required to raise the upstream ceiling.

2. **Improving question-conditioned evidence selection — PARTIALLY / CONDITIONALLY SUPPORTED (insufficient alone):**  
   Localizing textual evidence to `±4s` (`E7_w4`) yields only `+3.50` pp over `E3` (`0.4200` vs `0.3850`), while `±1s` (`E7_w1`) drops `-6.83` pp due to out-of-window targets. Localizing O2-250 continuous embeddings (`E8_w1/w2/w4`) yields no significant overall gain over `E6` (`-0.50` to `+1.17` pp), though `E8_w1` reaches `0.5857` on in-window numerical targets. Crucially, even **perfect** event lists (`E1`) leave frozen Qwen at `0.5567`, proving that evidence selection alone cannot solve relational QA while Qwen's reasoning remains frozen.

3. **Addressing frozen-Qwen reasoning limitations — STRONGLY SUPPORTED (largest single bottleneck):**  
   Given perfect ground-truth events (`E1`), frozen Qwen3.5-9B fails on `44.33%` of questions (`E0 - E1 = +0.4433`, 95% CI `[+0.3962, +0.4912]`). Given identical decoded/generated event lists, frozen Qwen trails deterministic retrieval by `27.67` pp (`E2 - E3`) and `23.33` pp (`E4 - E5`), and fails to select over half of the targets that are *present* in the list.

4. **Retaining O2-250 without further architectural changes — NOT SUPPORTED:**  
   O2-250 direct continuous QA (`E6`, `0.4533`) trails deterministic retrieval over its own generated `joint_list` (`E4`, `0.6117`) by `15.83` pp (`[+0.1009, +0.2158]`), trails native Viterbi deterministic retrieval (`E2`, `0.6617`) by `20.83` pp, and exhibits poor `NONE` calibration (`0.4535`). Meaningful relational QA gains require addressing frozen Qwen's reasoning/selection bottleneck (e.g., LLM-side adaptation or structured symbolic/tool-assisted retrieval) alongside stronger musical event representations.
