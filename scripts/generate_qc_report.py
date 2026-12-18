#!/usr/bin/env python3
"""Generate consolidated Markdown research report from summary_metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

SUMMARY_PATH = Path("experiments/qc_retrieval/summary_metrics.json")
MANIFEST_SUMMARY = Path("experiments/qc_retrieval/manifests/manifest_summary.json")
REPORT_PATH = Path("experiments/qc_retrieval/REPORT.md")


def fmt(val, digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def main():
    s = json.loads(SUMMARY_PATH.read_text())
    ms = json.loads(MANIFEST_SUMMARY.read_text())

    lines = []
    a = lines.append

    a("# Question-Conditioned Residual Cross-Attention in BeatLLM")
    a("")
    a("**Date:** 2026-12-18  ")
    a("**Branch:** `research/question-conditioned-retrieval` (branched from `publication-cleanup` `3be24bc`)  ")
    a("**Base checkpoint:** O2-250 (`step-000250.pt`, SHA-256 `36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`)  ")
    a("**Outcome:** **Negative / Null for question-conditioned retrieval.** Arm C (question-conditioned residual cross-attention) achieved `0.4700` within-50 ms accuracy on 20–30 s relational timestamp retrieval, identical to Arm B (question-independent residual cross-attention, `0.4700`; paired diff `+0.0000`, 95% CI `[-0.0131, +0.0136]`) and slightly below Arm A (ordinary continuation, `0.4900`; diff `-0.0200`, 95% CI `[-0.0413, -0.0031]`). Causal controls confirm that Arm C strongly uses musical features (`donor` and `zero_audio` drop accuracy from `0.5133` to `0.1550` and `0.1350`) while ignoring the retrieval module's question conditioning (`wrong_question` and `null_question` leave `96.0%` and `95.5%` of responses byte-identical).")
    a("")
    a("---")
    a("")
    a("## 1. Experimental Setup & Provenance")
    a("")
    a("### Architecture & Arms")
    a("All arms preserve the frozen Explore This V2 encoder, Transformer (1024-D), Grid (101-D), and Subgrid (536-D) streams, O2-250 multistream adapter initialization (3,139,066 parameters), frozen Qwen3.5-9B (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`), 50 Hz native textual timestamp anchors (`v2_crop_relative`), chronological token ordering, and token-mean autoregressive cross-entropy.")
    a("")
    a("For Arms B and C, `ResidualCrossAttentionRetriever` (`beatllm/adapters/retrieval.py`) operates on the 256-D contextualized 3-stream representation `H` prior to `adapter.output` (`256 -> 4096`):")
    a("1. Ordered native frozen Qwen question-token embeddings `e_q` are projected to 256-D with sinusoidal positional encodings (`q_proj`, `q_pos_proj`).")
    a("2. Each temporal position `h_t` cross-attends to `e_q` (`question_attn`, 8 heads, width 256), forming `query = LayerNorm(h_t + q_cond)`.")
    a("3. `query` cross-attends over all valid 3-stream tokens `H` (`music_attn`, 8 heads, width 256), and updates `h_tilde_t = h_t + alpha * out_proj(retrieved_t)` with near-zero initialization (`alpha = 0.01`, `out_proj` std `0.01`).")
    a("4. **Arm B** feeds a constant 1-token zero tensor instead of `e_q`, matching Arm C's exact architecture, parameter count (4,864,507 total; 1,725,441 new), and initialization.")
    a("5. **Arm D** removes the retrieval module and places the user question before the musical sequence inside the Qwen chat template (`<|im_start|>user\\n{question}\\n{musical}<|im_end|>...`).")
    a("")
    a("### Shared Training Mixture & Schedule")
    a(f"- **Manifest:** `experiments/qc_retrieval/manifests/train_250.jsonl` ({ms['train_rows']} rows, {ms['train_unique_recordings']} unique training recordings, 0 overlap with development).")
    a(f"- **Task distribution (25 each):** {', '.join(f'`{k}` ({v})' for k, v in sorted(ms['train_tasks'].items()))}.")
    a(f"- **Duration distribution:** {', '.join(f'{k}s ({v})' for k, v in sorted(ms['train_durations_s'].items(), key=lambda x: int(x[0])))}.")
    a("- **Optimization:** 250 optimizer updates, `batch_size=1`, AdamW (`lr=2e-5`, `weight_decay=0.01`), 25-update linear warmup + 250-update cosine decay, gradient clipping `1.0`, `target_only_logits=True`, Qwen activation checkpointing (`use_cache=False`, dropout eval), seed `20261218`.")
    a("")
    a("| Arm | Adapter Params | Retriever Params | Total Trainable | Throughput (upd/s) | Peak GPU Mem (GiB) | Loss (first 25 -> last 25) | Final `alpha` | Final Checkpoint SHA-256 |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for arm in ("A", "B", "C", "D"):
        tr = s["training"][arm]
        alpha_s = f"{tr['final_alpha']:.5f}" if tr["final_alpha"] is not None else "—"
        a(f"| {arm} | {tr['adapter_params']:,} | {tr['retriever_params']:,} | {tr['total_trainable_params']:,} | {tr['updates_per_s']:.3f} | {tr['peak_allocated_gib']:.2f} | {tr['mean_loss_first25']:.4f} -> {tr['mean_loss_last25']:.4f} | {alpha_s} | `{tr['final_checkpoint_sha256'][:16]}...` |")
    a("")
    a("### Recording-Disjoint Relational Evaluation Panel")
    a(f"- **Manifest:** `experiments/qc_retrieval/manifests/eval_relational.jsonl` ({ms['eval_rows']} rows across {ms['eval_unique_recordings']} development recordings; 0 overlap with training).")
    a(f"- **Structure:** 30 recordings per duration (5, 10, 20, 30 s) × 5 relational tasks (`first_after`, `last_before`, `next_downbeat`, `previous_downbeat`, `nearest_downbeat` = 120 rows/task, 150 rows/duration), {ms['eval_none_targets']} `NONE`-target examples, and {ms['eval_held_out_formulations']} held-out question formulations.")
    a("")
    a("---")
    a("")
    a("## 2. Relational Rhythmic QA Results")
    a("")
    a("### By Audio Duration (Within-50 ms Accuracy / Exact Accuracy / MAE on Valid Non-NONE)")
    a("| System | Overall (600) | 5 s (150) | 10 s (150) | 20 s (150) | 30 s (150) | 20–30 s (300) | MAE (ms) | Invalid Non-NONE | NONE Acc (n=86) | Held-out Form (n=200) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ("O2_250", "A", "B", "C", "D"):
        r = s["relational"][arm]
        ov = r["overall"]
        bd = r["by_duration"]
        ho = r["by_formulation"]["held_out"]
        a(
            f"| {arm} | {ov['within_50ms']:.3f} / {ov['exact_acc']:.3f} | "
            f"{bd['5']['within_50ms']:.3f} | {bd['10']['within_50ms']:.3f} | "
            f"{bd['20']['within_50ms']:.3f} | {bd['30']['within_50ms']:.3f} | "
            f"**{bd['20_30']['within_50ms']:.3f}** | {ov['mae_ms']:.1f} | "
            f"{ov['invalid_non_none_count']} ({ov['invalid_non_none_rate']*100:.1f}%) | "
            f"{ov['none_acc']:.3f} | {ho['within_50ms']:.3f} |"
        )
    a("")
    a("### By Relational Task (All Durations, Within-50 ms / Exact Accuracy)")
    a("| System | `first_after` | `last_before` | `next_downbeat` | `previous_downbeat` | `nearest_downbeat` |")
    a("|---|---:|---:|---:|---:|---:|")
    for arm in ("O2_250", "A", "B", "C", "D"):
        bt = s["relational"][arm]["by_task"]
        a(
            f"| {arm} | "
            + " | ".join(f"{bt[t]['within_50ms']:.3f} / {bt[t]['exact_acc']:.3f}" for t in ("first_after", "last_before", "next_downbeat", "previous_downbeat", "nearest_downbeat"))
            + " |"
        )
    a("")
    a("---")
    a("")
    a("## 3. Event Tracking & Standard Rhythmic QA (5, 10, 20, 30 s Panels)")
    a("")
    a("| Panel | System | Beat F20/F50/F70 | Beat P/R@50 | Beat MAE (ms) | Beat AbsCntErr (Miss/Add) | Downbeat F20/F50/F70 | Joint Beat/DB F50 | Tempo Exact/±4% (MAE) | Beats/Bar Exact/1stNum | Strict Valid / EOS | Latency (s) | Tokens |")
    a("|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|")
    for panel in ("dev5s", "dev10s", "dev20s", "dev30s"):
        for arm in ("O2_250", "A", "B", "C", "D"):
            d = s["dev_panels"][panel][arm]
            bt = d["by_task"]
            bl = bt["beat_list"]["beat"]
            dl = bt["downbeat_list"]["downbeat"]
            jl_b = bt["joint_list"]["beat"]
            jl_d = bt["joint_list"]["downbeat"]
            tp = bt["overall_tempo"]
            bp = bt["beats_per_complete_bar"]
            a(
                f"| {panel} | {arm} | "
                f"{bl['20']['f1']:.3f}/{bl['50']['f1']:.3f}/{bl['70']['f1']:.3f} | "
                f"{bl['50']['precision']:.3f}/{bl['50']['recall']:.3f} | "
                f"{fmt(bl['mae_ms'], 1)} | "
                f"{bl['mean_abs_count_err']:.2f} ({bl['mean_missing']:.1f}/{bl['mean_additional']:.1f}) | "
                f"{dl['20']['f1']:.3f}/{dl['50']['f1']:.3f}/{dl['70']['f1']:.3f} | "
                f"{jl_b['50']['f1']:.3f}/{jl_d['50']['f1']:.3f} | "
                f"{tp['exact_acc']:.3f}/{tp['within_4pct_acc']:.3f} ({fmt(tp['mae_bpm'], 1)}) | "
                f"{bp['exact_acc']:.3f}/{bp['first_num_acc']:.3f} | "
                f"{d['strict_valid']:.3f}/{d['eos_rate']:.3f} | "
                f"{d['mean_latency_s']:.2f} | {d['mean_input_tokens']:.0f} |"
            )
    a("")
    a("---")
    a("")
    a("## 4. Recording-Clustered Paired Bootstrap Comparisons")
    a("")
    a("| Comparison | Metric | Diff (X − Y) | 95% Paired Bootstrap CI | Mean X | Mean Y | Recordings |")
    a("|---|---|---:|---|---:|---:|---:|")
    for k, v in s["bootstrap"].items():
        a(f"| `{k}` | — | {v['diff']:+.4f} | `[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]` | {v['mean_x']:.4f} | {v['mean_y']:.4f} | {v['n_recs']} |")
    a("")
    a("---")
    a("")
    a("## 5. Causal Controls on Arm C (600-Row Relational Panel)")
    a("")
    a("| Condition | Overall Within-50 ms | Overall Exact | 20–30 s Within-50 ms | MAE (ms) | Identical to Actual |")
    a("|---|---:|---:|---:|---:|---:|")
    act = s["relational"]["C"]
    a(f"| `actual` (Arm C) | {act['overall']['within_50ms']:.4f} | {act['overall']['exact_acc']:.4f} | {act['by_duration']['20_30']['within_50ms']:.4f} | {act['overall']['mae_ms']:.1f} | 1.0000 |")
    for ctrl in ("wrong_question", "null_question", "donor", "zero_audio"):
        c = s["causal_controls"][ctrl]
        a(f"| `{ctrl}` | {c['overall']['within_50ms']:.4f} | {c['overall']['exact_acc']:.4f} | {c['by_duration']['20_30']['within_50ms']:.4f} | {fmt(c['overall']['mae_ms'], 1)} | {c['identical_to_actual_rate']:.4f} |")
    a("")
    a("---")
    a("")
    a("## 6. Scientific Conclusions")
    a("")
    a("1. **Does residual cross-attention improve upon the existing Transformer adapter?**  ")
    a("   **No.** Arm B (question-independent cross-attention) and Arm C (question-conditioned cross-attention) both scored `0.4700` on 20–30 s relational timestamp retrieval, trailing Arm A (ordinary continuation without the new module, `0.4900`). While Arm A improved over untouched O2-250 (`0.4467`, paired diff `+0.0433`, 95% CI `[+0.0102, +0.0772]`), adding the residual cross-attention capacity provided no additional benefit.")
    a("")
    a("2. **Does question conditioning improve upon question-independent cross-attention?**  ")
    a("   **No.** Arm C vs. Arm B on 20–30 s relational retrieval is `+0.0000` (95% CI `[-0.0131, +0.0136]`), and `-0.0033` overall (`[-0.0137, +0.0071]`), failing the ≥ 3 percentage-point gate.")
    a("")
    a("3. **Can simpler question-first serialization achieve the same improvement?**  ")
    a("   **No — it substantially degrades performance.** Arm D dropped 20–30 s relational accuracy to `0.3100` (`C - D = +0.1600`, 95% CI `[+0.0937, +0.2302]`), collapsed `NONE` target accuracy to `0.035` (vs `0.651–0.686`), and degraded joint downbeat F50 across all durations (`0.265–0.381`).")
    a("")
    a("4. **Does the learned retrieval module genuinely use the question and the musical input?**  ")
    a("   **It uses the musical input, but does not use question conditioning in the retrieval module.** Swapping audio features (`donor`) or zeroing them (`zero_audio`) collapses Arm C's relational accuracy from `0.5133` to `0.1550` and `0.1350`, respectively. However, feeding a wrong timestamp question (`wrong_question`) or zeroing the question input (`null_question`) to the retrieval module leaves `96.0%` and `95.5%` of responses byte-identical, and `alpha` remained at `0.00983` (vs `0.01000` initialization). Frozen Qwen already has direct access to the question in its own prompt, so gradient signals did not drive the small residual branch to specialize on question-conditioned retrieval within 250 updates.")
    a("")
    a("5. **Is further investigation scientifically justified given the previous negative results?**  ")
    a("   **Not for this residual cross-attention mechanism or temporal compression.** Per the pre-declared stopping rules, because question conditioning produced zero gain over Arm B and causal controls showed the retrieval branch is functionally bypassed for question information, we treat this hypothesis as negative and do **not** proceed to hyperparameter search, seed replication, or temporal compression.")

    REPORT_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
