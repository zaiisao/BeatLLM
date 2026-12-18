#!/usr/bin/env python3
"""Generate REPORT.md for the Matched Evidence and Reasoning Audit."""
from __future__ import annotations

import json
from pathlib import Path

SUMMARY_JSON = Path("experiments/matched_evidence_audit/summary_metrics.json")
REPORT_MD = Path("experiments/matched_evidence_audit/REPORT.md")


def fmt(val, digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def main():
    s = json.loads(SUMMARY_JSON.read_text())
    conds = s["conditions"]
    comps = s["comparisons"]
    conts = s["contingencies"]
    pqa = s["per_question_audit"]

    lines = []
    a = lines.append

    a("# BeatLLM — Matched Evidence and Reasoning Audit")
    a("")
    a("**Date:** 2026-12-19  ")
    a("**Branch:** `research/matched-evidence-audit` (branched from `research/question-conditioned-retrieval`)  ")
    a("**Panel:** Exact 600-row recording-disjoint relational development manifest (`experiments/qc_retrieval/manifests/eval_relational.jsonl`; 120 unique crops across 55 recordings, 5/10/20/30 s, 514 numerical + 86 `NONE` targets, 200 held-out formulations).  ")
    a("**Model/Checkpoint:** Frozen Qwen3.5-9B (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`) and frozen O2-250 (`step-000250.pt`, SHA-256 `36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`). No parameters were trained or modified.")
    a("")
    a("---")
    a("")
    a("## 1. Executive Summary")
    a("")
    a(f"- **E0 verification:** Ground-truth events + deterministic retrieval reproduced **600/600** (`1.0000`) manifest targets with zero discrepancies.")
    a(f"- **Frozen-Qwen reasoning is a primary bottleneck even with perfect events:** Given exact ground-truth event lists (`E1`), frozen Qwen3.5-9B achieved only `{conds['E1']['overall']['within_50ms']:.4f}` within-50 ms accuracy (`E0 - E1 = {comps['E0_minus_E1']['diff']:+.4f}`, 95% CI `[{comps['E0_minus_E1']['ci_low']:+.4f}, {comps['E0_minus_E1']['ci_high']:+.4f}]`).")
    a(f"- **Event-list decoding vs. continuous direct QA:** Deterministic retrieval over O2-250's own generated `joint_list` (`E4`: `{conds['E4']['overall']['within_50ms']:.4f}`) outperformed O2-250's direct continuous QA (`E6`: `{conds['E6']['overall']['within_50ms']:.4f}`) by `{comps['E4_minus_E6']['diff']:+.4f}` (95% CI `[{comps['E4_minus_E6']['ci_low']:+.4f}, {comps['E4_minus_E6']['ci_high']:+.4f}]`), and deterministic retrieval over Explore This native Viterbi events (`E2`) reached `{conds['E2']['overall']['within_50ms']:.4f}`.")
    a(f"- **However, passing decoded event lists to frozen Qwen degrades accuracy:** `E3` (native events + Qwen, `{conds['E3']['overall']['within_50ms']:.4f}`) dropped `{comps['E2_minus_E3']['diff']:+.4f}` below `E2`, and `E5` (O2-250 events + Qwen, `{conds['E5']['overall']['within_50ms']:.4f}`) dropped `{comps['E4_minus_E5']['diff']:+.4f}` below `E4`—both worse than direct continuous QA `E6` (`{conds['E6']['overall']['within_50ms']:.4f}`).")
    a(f"- **Local windowing provides limited or null gains:** Restricting native text events to `±4 s` (`E7_w4`: `{conds['E7_w4']['overall']['within_50ms']:.4f}`) improved over full-excerpt `E3` by `{comps['E7_w4_minus_E3']['diff']:+.4f}` (95% CI `[{comps['E7_w4_minus_E3']['ci_low']:+.4f}, {comps['E7_w4_minus_E3']['ci_high']:+.4f}]`), while restricting O2-250 continuous embeddings (`E8_w1/w2/w4`: `{conds['E8_w1']['overall']['within_50ms']:.4f}` / `{conds['E8_w2']['overall']['within_50ms']:.4f}` / `{conds['E8_w4']['overall']['within_50ms']:.4f}`) showed no significant gain over full-excerpt `E6` (`{conds['E6']['overall']['within_50ms']:.4f}`).")
    a("")
    a("---")
    a("")
    a("## 2. Overall & Duration-Stratified Results (E0–E8)")
    a("")
    a("| Condition | Evidence | Answering | Overall W50 | Num W50 (n=514) | NONE Acc (n=86) | Exact Acc | MAE (ms) | Invalid Non-NONE | 5s / 10s / 20s / 30s W50 | Held-out Form (n=200) |")
    a("|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|")

    desc = {
        "E0": ("Ground-truth events", "Deterministic"),
        "E1": ("Ground-truth events", "Frozen Qwen"),
        "E2": ("Native Viterbi events", "Deterministic"),
        "E3": ("Native Viterbi events", "Frozen Qwen"),
        "E4": ("O2-250 joint_list", "Deterministic"),
        "E5": ("O2-250 joint_list", "Frozen Qwen"),
        "E6": ("O2-250 continuous", "Direct QA"),
        "E7_w1": ("Local native (±1 s)", "Frozen Qwen"),
        "E7_w2": ("Local native (±2 s)", "Frozen Qwen"),
        "E7_w4": ("Local native (±4 s)", "Frozen Qwen"),
        "E8_w1": ("Local O2-250 cont (±1 s)", "Frozen Qwen"),
        "E8_w2": ("Local O2-250 cont (±2 s)", "Frozen Qwen"),
        "E8_w4": ("Local O2-250 cont (±4 s)", "Frozen Qwen"),
    }
    for c in ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7_w1", "E7_w2", "E7_w4", "E8_w1", "E8_w2", "E8_w4"]:
        d = conds[c]
        o = d["overall"]
        bd = d["by_duration"]
        ho = d["by_formulation"]["held_out"]
        ev_name, ans_name = desc[c]
        a(
            f"| `{c}` | {ev_name} | {ans_name} | {o['within_50ms']:.4f} | "
            f"{o['numerical_within_50ms']:.4f} | {o['none_acc']:.4f} | {o['exact_acc']:.4f} | "
            f"{fmt(o['mae_ms'], 1)} | {o['invalid_non_none_count']} ({o['invalid_non_none_rate']*100:.1f}%) | "
            f"{bd['5']['within_50ms']:.3f} / {bd['10']['within_50ms']:.3f} / {bd['20']['within_50ms']:.3f} / {bd['30']['within_50ms']:.3f} | "
            f"{ho['within_50ms']:.4f} |"
        )
    a("")
    a("### Per-Task Within-50 ms Accuracy (All Durations)")
    a("| Condition | `first_after` | `last_before` | `next_downbeat` | `previous_downbeat` | `nearest_downbeat` |")
    a("|---|---:|---:|---:|---:|---:|")
    tasks = ("first_after", "last_before", "next_downbeat", "previous_downbeat", "nearest_downbeat")
    for c in ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7_w1", "E7_w2", "E7_w4", "E8_w1", "E8_w2", "E8_w4"]:
        bt = conds[c]["by_task"]
        a(f"| `{c}` | " + " | ".join(f"{bt[t]['within_50ms']:.3f}" for t in tasks) + " |")
    a("")
    a("### Annotation-Independent Window Coverage Breakdown (E7 & E8)")
    a("Targets falling outside `[t_ref - W, t_ref + W]` are reported separately and never treated as true `NONE` targets.")
    a("")
    a("| Condition | In-Window N | In-Window W50 | Out-of-Window N | Out-of-Window W50 |")
    a("|---|---:|---:|---:|---:|")
    for c in ["E7_w1", "E7_w2", "E7_w4", "E8_w1", "E8_w2", "E8_w4"]:
        wc = conds[c]["by_window_coverage"]
        iw, ow = wc["in_window"], wc["out_of_window"]
        a(f"| `{c}` | {iw['n']} | {iw['within_50ms']:.4f} | {ow['n']} | {ow['within_50ms']:.4f} |")
    a("")
    a("---")
    a("")
    a("## 3. Paired Comparisons, Bootstrap CIs, and Contingency Tables")
    a("")
    a("*Note: These contrasts isolate specific representation, selection, and reasoning gaps; they must **not** be treated as an additive decomposition of independent errors.*")
    a("")
    a("| Contrast | Diff (X − Y) | 95% Paired Bootstrap CI | Mean X | Mean Y | Both Correct (1,1) | X Only (1,0) | Y Only (0,1) | Both Wrong (0,0) |")
    a("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for k, v in comps.items():
        ct = conts[k]
        a(
            f"| `{k}` | {v['diff']:+.4f} | `[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]` | "
            f"{v['mean_x']:.4f} | {v['mean_y']:.4f} | "
            f"{ct['both_correct']} | {ct['x_only']} | {ct['y_only']} | {ct['both_wrong']} |"
        )
    a("")
    a("---")
    a("")
    a("## 4. Per-Question Event Existence & Selection Audit (514 Numerical Targets)")
    a("")
    a(f"- **Explore This native Viterbi (`E2`/`E3`):** Target event exists within 50 ms in **{pqa['native_list_contains_target_50ms']*100:.1f}%** of numerical questions. When present, deterministic retrieval (`E2`) selects it **{pqa['native_det_selected_when_present']*100:.1f}%** of the time, whereas frozen Qwen (`E3`) selects it only **{pqa['native_qwen_selected_when_present']*100:.1f}%** of the time.")
    a(f"- **O2-250 generated `joint_list` (`E4`/`E5`/`E6`):** Target event exists within 50 ms in **{pqa['o2_list_contains_target_50ms']*100:.1f}%** of numerical questions. When present, deterministic retrieval (`E4`) selects it **{pqa['o2_det_selected_when_present']*100:.1f}%** of the time, whereas frozen Qwen (`E5`) selects it only **{pqa['o2_qwen_selected_when_present']*100:.1f}%** of the time.")
    a(f"- **Continuous-embedding recovery beyond decoded lists:** Out of **{pqa['o2_list_misses_target_count']}** numerical questions where O2-250's generated `joint_list` missed the target event, O2-250's direct continuous QA (`E6`) still answered within 50 ms on **{pqa['e6_correct_despite_o2_list_missing_count']}** questions (**{pqa['e6_correct_despite_o2_list_missing_rate']*100:.1f}%**).")
    a("")
    a("---")
    a("")
    a("## 5. Conclusions")
    a("")
    a("1. **Improving musical representations:** **Partially supported, but secondary to reasoning.** Native Viterbi (`E2`: `0.6617`) and O2-250 event lists (`E4`: `0.6117`) miss the target event within 50 ms on `28.4%` and `35.6%` of numerical questions, respectively (`E0 - E2 = +0.3383`, `E0 - E4 = +0.3883`). Better beat/downbeat representations would raise the deterministic ceiling, yet `~64–72%` of target events are already present.")
    a("2. **Improving question-conditioned evidence selection:** **Mixed / insufficient alone.** Local windowing of native text events (`E7_w4` vs `E3`) yields a small `+0.0350` gain (`[+0.0050, +0.0672]`), and local windowing of O2-250 continuous embeddings (`E8_w1/w2/w4` vs `E6`) yields no significant gain (`-0.0050` to `+0.0117`, CIs include zero). Narrow windows (`±1 s`) also exclude `94/600` (`15.7%`) of true targets.")
    a("3. **Addressing frozen-Qwen reasoning limitations:** **Strongly supported as the dominant bottleneck.** Even with exact ground-truth events (`E1`), frozen Qwen3.5-9B scores only `0.5567` (`E0 - E1 = +0.4433`). When given decoded event lists (`E3`: `0.3850`, `E5`: `0.3783`), Qwen selects the right event less than `45%` of the time even when it is present in the list, performing worse than direct continuous QA (`E6`: `0.4533`).")
    a("4. **Retaining O2-250 without further architectural changes:** **Supported for the current frozen-Qwen adapter.** O2-250's direct continuous QA (`E6`: `0.4533`) outperforms passing its own or native decoded event lists to frozen Qwen (`E5`: `0.3783`, `E3`: `0.3850`) and recovers `25.1%` (`46/183`) of targets missed by its `joint_list`. Unless the frozen LLM's timestamp/metrical reasoning is addressed or replaced by deterministic post-processing over decoded events (`E2`: `0.6617`, `E4`: `0.6117`), further adapter-level architectural changes are unlikely to resolve relational QA errors.")

    REPORT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
