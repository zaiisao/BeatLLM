# Question-Conditioned Residual Cross-Attention in BeatLLM

**Date:** 2026-12-18  
**Branch:** `research/question-conditioned-retrieval` (branched from `publication-cleanup` `3be24bc`)  
**Base checkpoint:** O2-250 (`step-000250.pt`, SHA-256 `36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`)  
**Outcome:** **Negative / Null for question-conditioned retrieval.** Arm C (question-conditioned residual cross-attention) achieved `0.4700` within-50 ms accuracy on 20–30 s relational timestamp retrieval, identical to Arm B (question-independent residual cross-attention, `0.4700`; paired diff `+0.0000`, 95% CI `[-0.0131, +0.0136]`) and slightly below Arm A (ordinary continuation, `0.4900`; diff `-0.0200`, 95% CI `[-0.0413, -0.0031]`). Causal controls confirm that Arm C strongly uses musical features (`donor` and `zero_audio` drop accuracy from `0.5133` to `0.1550` and `0.1350`) while ignoring the retrieval module's question conditioning (`wrong_question` and `null_question` leave `96.0%` and `95.5%` of responses byte-identical).

---

## 1. Experimental Setup & Provenance

### Architecture & Arms
All arms preserve the frozen Explore This V2 encoder, Transformer (1024-D), Grid (101-D), and Subgrid (536-D) streams, O2-250 multistream adapter initialization (3,139,066 parameters), frozen Qwen3.5-9B (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`), 50 Hz native textual timestamp anchors (`v2_crop_relative`), chronological token ordering, and token-mean autoregressive cross-entropy.

For Arms B and C, `ResidualCrossAttentionRetriever` (`beatllm/adapters/retrieval.py`) operates on the 256-D contextualized 3-stream representation `H` prior to `adapter.output` (`256 -> 4096`):
1. Ordered native frozen Qwen question-token embeddings `e_q` are projected to 256-D with sinusoidal positional encodings (`q_proj`, `q_pos_proj`).
2. Each temporal position `h_t` cross-attends to `e_q` (`question_attn`, 8 heads, width 256), forming `query = LayerNorm(h_t + q_cond)`.
3. `query` cross-attends over all valid 3-stream tokens `H` (`music_attn`, 8 heads, width 256), and updates `h_tilde_t = h_t + alpha * out_proj(retrieved_t)` with near-zero initialization (`alpha = 0.01`, `out_proj` std `0.01`).
4. **Arm B** feeds a constant 1-token zero tensor instead of `e_q`, matching Arm C's exact architecture, parameter count (4,864,507 total; 1,725,441 new), and initialization.
5. **Arm D** removes the retrieval module and places the user question before the musical sequence inside the Qwen chat template (`<|im_start|>user\n{question}\n{musical}<|im_end|>...`).

### Shared Training Mixture & Schedule
- **Manifest:** `experiments/qc_retrieval/manifests/train_250.jsonl` (250 rows, 142 unique training recordings, 0 overlap with development).
- **Task distribution (25 each):** `beat_list` (25), `beats_per_complete_bar` (25), `downbeat_list` (25), `first_after` (25), `joint_list` (25), `last_before` (25), `nearest_downbeat` (25), `next_downbeat` (25), `overall_tempo` (25), `previous_downbeat` (25).
- **Duration distribution:** 5s (46), 10s (41), 15s (41), 20s (41), 25s (41), 30s (40).
- **Optimization:** 250 optimizer updates, `batch_size=1`, AdamW (`lr=2e-5`, `weight_decay=0.01`), 25-update linear warmup + 250-update cosine decay, gradient clipping `1.0`, `target_only_logits=True`, Qwen activation checkpointing (`use_cache=False`, dropout eval), seed `20261218`.

| Arm | Adapter Params | Retriever Params | Total Trainable | Throughput (upd/s) | Peak GPU Mem (GiB) | Loss (first 25 -> last 25) | Final `alpha` | Final Checkpoint SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A | 3,139,066 | 0 | 3,139,066 | 0.192 | 23.41 | 0.3962 -> 0.4792 | — | `27b956af28e94fd0...` |
| B | 3,139,066 | 1,725,441 | 4,864,507 | 0.174 | 23.45 | 0.3920 -> 0.4776 | 0.00982 | `8d9908ef575e95cc...` |
| C | 3,139,066 | 1,725,441 | 4,864,507 | 0.197 | 23.45 | 0.3888 -> 0.4825 | 0.00983 | `8835dbaa85f2ed1e...` |
| D | 3,139,066 | 0 | 3,139,066 | 0.185 | 23.41 | 0.8266 -> 0.6273 | — | `c3084787d918f9d9...` |

### Recording-Disjoint Relational Evaluation Panel
- **Manifest:** `experiments/qc_retrieval/manifests/eval_relational.jsonl` (600 rows across 55 development recordings; 0 overlap with training).
- **Structure:** 30 recordings per duration (5, 10, 20, 30 s) × 5 relational tasks (`first_after`, `last_before`, `next_downbeat`, `previous_downbeat`, `nearest_downbeat` = 120 rows/task, 150 rows/duration), 86 `NONE`-target examples, and 200 held-out question formulations.

---

## 2. Relational Rhythmic QA Results

### By Audio Duration (Within-50 ms Accuracy / Exact Accuracy / MAE on Valid Non-NONE)
| System | Overall (600) | 5 s (150) | 10 s (150) | 20 s (150) | 30 s (150) | 20–30 s (300) | MAE (ms) | Invalid Non-NONE | NONE Acc (n=86) | Held-out Form (n=200) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O2_250 | 0.453 / 0.283 | 0.473 | 0.447 | 0.467 | 0.427 | **0.447** | 511.1 | 11 (2.1%) | 0.453 | 0.475 |
| A | 0.522 / 0.315 | 0.567 | 0.540 | 0.480 | 0.500 | **0.490** | 442.6 | 20 (3.9%) | 0.651 | 0.480 |
| B | 0.517 / 0.325 | 0.573 | 0.553 | 0.473 | 0.467 | **0.470** | 451.3 | 21 (4.1%) | 0.686 | 0.475 |
| C | 0.513 / 0.322 | 0.553 | 0.560 | 0.467 | 0.473 | **0.470** | 457.8 | 21 (4.1%) | 0.686 | 0.465 |
| D | 0.305 / 0.147 | 0.307 | 0.293 | 0.313 | 0.307 | **0.310** | 768.6 | 1 (0.2%) | 0.035 | 0.275 |

### By Relational Task (All Durations, Within-50 ms / Exact Accuracy)
| System | `first_after` | `last_before` | `next_downbeat` | `previous_downbeat` | `nearest_downbeat` |
|---|---:|---:|---:|---:|---:|
| O2_250 | 0.592 / 0.358 | 0.492 / 0.308 | 0.408 / 0.275 | 0.392 / 0.258 | 0.383 / 0.217 |
| A | 0.583 / 0.358 | 0.542 / 0.325 | 0.508 / 0.333 | 0.517 / 0.325 | 0.458 / 0.233 |
| B | 0.567 / 0.358 | 0.525 / 0.308 | 0.508 / 0.375 | 0.517 / 0.342 | 0.467 / 0.242 |
| C | 0.558 / 0.367 | 0.525 / 0.308 | 0.508 / 0.367 | 0.525 / 0.325 | 0.450 / 0.242 |
| D | 0.408 / 0.175 | 0.308 / 0.175 | 0.208 / 0.100 | 0.275 / 0.117 | 0.325 / 0.167 |

---

## 3. Event Tracking & Standard Rhythmic QA (5, 10, 20, 30 s Panels)

| Panel | System | Beat F20/F50/F70 | Beat P/R@50 | Beat MAE (ms) | Beat AbsCntErr (Miss/Add) | Downbeat F20/F50/F70 | Joint Beat/DB F50 | Tempo Exact/±4% (MAE) | Beats/Bar Exact/1stNum | Strict Valid / EOS | Latency (s) | Tokens |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| dev5s | O2_250 | 0.640/0.659/0.669 | 0.641/0.750 | 9.9 | 2.90 (2.7/3.8) | 0.532/0.565/0.578 | 0.675/0.581 | 0.113/0.151 (28.0) | 0.122/0.694 | 0.932/0.932 | 2.66 | 1559 |
| dev5s | A | 0.626/0.651/0.659 | 0.650/0.713 | 10.4 | 2.61 (2.9/3.3) | 0.501/0.540/0.547 | 0.658/0.503 | 0.113/0.189 (28.6) | 0.122/0.633 | 0.964/0.964 | 1.98 | 1559 |
| dev5s | B | 0.642/0.660/0.668 | 0.656/0.728 | 9.9 | 2.69 (2.8/3.3) | 0.494/0.532/0.537 | 0.659/0.517 | 0.132/0.208 (28.1) | 0.122/0.612 | 0.961/0.961 | 2.13 | 1559 |
| dev5s | C | 0.620/0.648/0.655 | 0.644/0.717 | 9.9 | 2.75 (2.9/3.5) | 0.490/0.532/0.546 | 0.663/0.508 | 0.113/0.208 (28.4) | 0.122/0.653 | 0.961/0.961 | 2.05 | 1559 |
| dev5s | D | 0.564/0.597/0.620 | 0.648/0.619 | 11.9 | 2.85 (3.9/3.3) | 0.417/0.463/0.481 | 0.514/0.381 | 0.019/0.038 (41.7) | 0.082/0.592 | 0.921/0.925 | 2.59 | 1560 |
| dev10s | O2_250 | 0.658/0.697/0.712 | 0.686/0.768 | 11.1 | 4.93 (4.9/6.5) | 0.566/0.589/0.602 | 0.701/0.575 | 0.169/0.186 (28.6) | 0.107/0.804 | 0.914/0.918 | 4.04 | 3075 |
| dev10s | A | 0.631/0.680/0.697 | 0.686/0.734 | 11.6 | 5.32 (5.7/6.1) | 0.546/0.584/0.598 | 0.667/0.513 | 0.153/0.220 (25.6) | 0.054/0.643 | 0.932/0.935 | 3.57 | 3075 |
| dev10s | B | 0.630/0.671/0.687 | 0.679/0.724 | 11.3 | 5.39 (5.8/6.2) | 0.565/0.600/0.612 | 0.671/0.548 | 0.136/0.153 (26.2) | 0.054/0.607 | 0.928/0.928 | 3.98 | 3075 |
| dev10s | C | 0.638/0.683/0.699 | 0.684/0.745 | 11.9 | 5.54 (5.5/6.3) | 0.569/0.602/0.614 | 0.664/0.549 | 0.136/0.169 (27.8) | 0.054/0.625 | 0.935/0.935 | 3.61 | 3075 |
| dev10s | D | 0.608/0.651/0.670 | 0.693/0.660 | 11.5 | 4.59 (7.3/5.9) | 0.488/0.537/0.544 | 0.529/0.334 | 0.051/0.102 (51.0) | 0.018/0.464 | 0.863/0.863 | 4.65 | 3076 |
| dev20s | O2_250 | 0.654/0.698/0.713 | 0.697/0.748 | 11.2 | 9.31 (10.6/12.2) | 0.578/0.600/0.608 | 0.668/0.542 | 0.119/0.186 (28.3) | 0.000/0.746 | 0.864/0.875 | 7.08 | 6609 |
| dev20s | A | 0.548/0.597/0.626 | 0.618/0.624 | 12.9 | 10.39 (15.4/15.4) | 0.551/0.582/0.595 | 0.629/0.463 | 0.119/0.186 (22.8) | 0.000/0.695 | 0.824/0.844 | 7.95 | 6609 |
| dev20s | B | 0.545/0.596/0.623 | 0.627/0.617 | 13.0 | 11.08 (15.6/15.5) | 0.525/0.553/0.564 | 0.620/0.510 | 0.102/0.169 (25.7) | 0.000/0.712 | 0.844/0.854 | 7.47 | 6609 |
| dev20s | C | 0.576/0.621/0.641 | 0.640/0.652 | 12.2 | 10.36 (14.2/14.8) | 0.550/0.575/0.585 | 0.622/0.515 | 0.085/0.169 (27.0) | 0.000/0.729 | 0.831/0.858 | 7.32 | 6609 |
| dev20s | D | 0.554/0.605/0.631 | 0.741/0.573 | 12.7 | 15.08 (17.9/8.8) | 0.559/0.596/0.615 | 0.547/0.307 | 0.051/0.119 (41.7) | 0.000/0.610 | 0.800/0.837 | 7.48 | 6610 |
| dev30s | O2_250 | 0.614/0.677/0.706 | 0.682/0.723 | 12.7 | 13.03 (17.8/19.0) | 0.596/0.625/0.635 | 0.577/0.563 | 0.102/0.186 (32.0) | 0.000/0.763 | 0.837/0.858 | 9.85 | 10143 |
| dev30s | A | 0.513/0.578/0.619 | 0.598/0.606 | 14.2 | 16.03 (25.4/24.7) | 0.549/0.590/0.601 | 0.607/0.454 | 0.153/0.203 (28.8) | 0.000/0.729 | 0.803/0.817 | 11.48 | 10143 |
| dev30s | B | 0.467/0.529/0.572 | 0.564/0.545 | 14.4 | 17.39 (29.2/26.9) | 0.532/0.567/0.575 | 0.549/0.419 | 0.102/0.136 (31.1) | 0.000/0.712 | 0.817/0.841 | 11.91 | 10143 |
| dev30s | C | 0.529/0.586/0.625 | 0.620/0.605 | 13.6 | 16.64 (24.5/24.8) | 0.528/0.557/0.566 | 0.583/0.464 | 0.136/0.203 (30.2) | 0.000/0.712 | 0.800/0.831 | 10.61 | 10143 |
| dev30s | D | 0.491/0.541/0.567 | 0.734/0.479 | 13.3 | 25.85 (33.0/10.8) | 0.570/0.605/0.615 | 0.549/0.265 | 0.051/0.051 (48.1) | 0.000/0.661 | 0.790/0.827 | 9.98 | 10144 |

---

## 4. Recording-Clustered Paired Bootstrap Comparisons

| Comparison | Metric | Diff (X − Y) | 95% Paired Bootstrap CI | Mean X | Mean Y | Recordings |
|---|---|---:|---|---:|---:|---:|
| `C_vs_B_rel_overall_w50` | — | -0.0033 | `[-0.0137, +0.0071]` | 0.5133 | 0.5167 | 55 |
| `C_vs_B_rel_20_30_w50` | — | +0.0000 | `[-0.0131, +0.0136]` | 0.4700 | 0.4700 | 47 |
| `C_vs_A_rel_overall_w50` | — | -0.0083 | `[-0.0231, +0.0063]` | 0.5133 | 0.5217 | 55 |
| `C_vs_A_rel_20_30_w50` | — | -0.0200 | `[-0.0413, -0.0031]` | 0.4700 | 0.4900 | 47 |
| `C_vs_D_rel_overall_w50` | — | +0.2083 | `[+0.1584, +0.2585]` | 0.5133 | 0.3050 | 55 |
| `C_vs_D_rel_20_30_w50` | — | +0.1600 | `[+0.0937, +0.2302]` | 0.4700 | 0.3100 | 47 |
| `C_vs_O2_250_rel_overall_w50` | — | +0.0600 | `[+0.0309, +0.0899]` | 0.5133 | 0.4533 | 55 |
| `C_vs_O2_250_rel_20_30_w50` | — | +0.0233 | `[-0.0100, +0.0600]` | 0.4700 | 0.4467 | 47 |
| `A_vs_O2_250_rel_20_30_w50` | — | +0.0433 | `[+0.0102, +0.0772]` | 0.4900 | 0.4467 | 47 |
| `C_vs_B_dev30s_beat_list_beat_f50` | — | +0.0573 | `[+0.0159, +0.1062]` | 0.5863 | 0.5290 | 59 |
| `C_vs_B_dev30s_downbeat_list_downbeat_f50` | — | -0.0102 | `[-0.0362, +0.0104]` | 0.5569 | 0.5672 | 59 |
| `C_vs_B_dev30s_joint_list_beat_f50` | — | +0.0345 | `[-0.0164, +0.0930]` | 0.5834 | 0.5489 | 59 |
| `C_vs_B_dev30s_joint_list_downbeat_f50` | — | +0.0446 | `[-0.0023, +0.0938]` | 0.4640 | 0.4194 | 59 |
| `C_vs_A_dev30s_beat_list_beat_f50` | — | +0.0085 | `[-0.0314, +0.0457]` | 0.5863 | 0.5779 | 59 |
| `C_vs_A_dev30s_downbeat_list_downbeat_f50` | — | -0.0335 | `[-0.0811, +0.0111]` | 0.5569 | 0.5904 | 59 |
| `C_vs_A_dev30s_joint_list_beat_f50` | — | -0.0235 | `[-0.0899, +0.0380]` | 0.5834 | 0.6068 | 59 |
| `C_vs_A_dev30s_joint_list_downbeat_f50` | — | +0.0102 | `[-0.0356, +0.0552]` | 0.4640 | 0.4538 | 59 |

---

## 5. Causal Controls on Arm C (600-Row Relational Panel)

| Condition | Overall Within-50 ms | Overall Exact | 20–30 s Within-50 ms | MAE (ms) | Identical to Actual |
|---|---:|---:|---:|---:|---:|
| `actual` (Arm C) | 0.5133 | 0.3217 | 0.4700 | 457.8 | 1.0000 |
| `wrong_question` | 0.5117 | 0.3150 | 0.4667 | 462.6 | 0.9600 |
| `null_question` | 0.5117 | 0.3133 | 0.4733 | 461.7 | 0.9550 |
| `donor` | 0.1550 | 0.0933 | 0.1700 | 608.6 | 0.0983 |
| `zero_audio` | 0.1350 | 0.0950 | 0.1233 | 596.2 | 0.0783 |

---

## 6. Scientific Conclusions

1. **Does residual cross-attention improve upon the existing Transformer adapter?**  
   **No.** Arm B (question-independent cross-attention) and Arm C (question-conditioned cross-attention) both scored `0.4700` on 20–30 s relational timestamp retrieval, trailing Arm A (ordinary continuation without the new module, `0.4900`). While Arm A improved over untouched O2-250 (`0.4467`, paired diff `+0.0433`, 95% CI `[+0.0102, +0.0772]`), adding the residual cross-attention capacity provided no additional benefit.

2. **Does question conditioning improve upon question-independent cross-attention?**  
   **No.** Arm C vs. Arm B on 20–30 s relational retrieval is `+0.0000` (95% CI `[-0.0131, +0.0136]`), and `-0.0033` overall (`[-0.0137, +0.0071]`), failing the ≥ 3 percentage-point gate.

3. **Can simpler question-first serialization achieve the same improvement?**  
   **No — it substantially degrades performance.** Arm D dropped 20–30 s relational accuracy to `0.3100` (`C - D = +0.1600`, 95% CI `[+0.0937, +0.2302]`), collapsed `NONE` target accuracy to `0.035` (vs `0.651–0.686`), and degraded joint downbeat F50 across all durations (`0.265–0.381`).

4. **Does the learned retrieval module genuinely use the question and the musical input?**  
   **It uses the musical input, but does not use question conditioning in the retrieval module.** Swapping audio features (`donor`) or zeroing them (`zero_audio`) collapses Arm C's relational accuracy from `0.5133` to `0.1550` and `0.1350`, respectively. However, feeding a wrong timestamp question (`wrong_question`) or zeroing the question input (`null_question`) to the retrieval module leaves `96.0%` and `95.5%` of responses byte-identical, and `alpha` remained at `0.00983` (vs `0.01000` initialization). Frozen Qwen already has direct access to the question in its own prompt, so gradient signals did not drive the small residual branch to specialize on question-conditioned retrieval within 250 updates.

5. **Is further investigation scientifically justified given the previous negative results?**  
   **Not for this residual cross-attention mechanism or temporal compression.** Per the pre-declared stopping rules, because question conditioning produced zero gain over Arm B and causal controls showed the retrieval branch is functionally bypassed for question information, we treat this hypothesis as negative and do **not** proceed to hyperparameter search, seed replication, or temporal compression.
