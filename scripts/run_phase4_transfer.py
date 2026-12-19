#!/usr/bin/env python3
"""Section 8: Conditional transfer of R1 structured reasoning to native, O2-250 text lists, and O2-250 continuous embeddings."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from beatllm.adapters.multistream import FullResolutionRhythmAdapter
from beatllm.backbones.qwen import generate as qwen_generate, load_qwen
from beatllm.encoders.base import FeatureStream, MusicalFeatures
from beatllm.model import BeatLLM
from beatllm.representations.temporal import AnchorConfig, compose_question_embeddings, interleave_explicit_anchors
from beatllm.training import load_checkpoint

O2_250_CKPT = Path(
    "/disk3/jaehoon/BeatLLM-migration/length-agnostic-temporal-grounding/"
    "research/continuation_optimizer_audit/runs/O2/step-000250.pt"
)
QWEN_PATH = (
    "/disk3/hf_cache/mir_llm_embedding_poc_v2/hub/models--Qwen--Qwen3.5-9B/"
    "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
REL_MANIFEST = Path("experiments/qc_retrieval/manifests/eval_relational.jsonl")
NATIVE_PANEL = Path("experiments/constrained_event_selection_audit/native/panel.jsonl")
O2_PANEL = Path("experiments/constrained_event_selection_audit/o2/panel.jsonl")
OUT_DIR = Path("experiments/atomic_temporal_reasoning_audit")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def load_feature_cache(path: str | Path, *, device: str | torch.device = "cpu") -> MusicalFeatures:
    with np.load(Path(path), allow_pickle=False) as archive:
        info = json.loads(str(archive["__metadata_json"].item()))
        streams = {}
        for name, spec in info["streams"].items():
            values = torch.as_tensor(np.array(archive[f"{name}__values"], copy=True), device=device)
            times = torch.as_tensor(np.array(archive[f"{name}__times_s"], copy=True), device=device)
            valid = (
                torch.as_tensor(np.array(archive[f"{name}__valid"], copy=True), device=device).bool()
                if spec["has_valid"]
                else None
            )
            streams[name] = FeatureStream(values, times, valid, name, spec.get("metadata", {}))
        features = MusicalFeatures(
            streams, info["frame_rate_hz"], info["duration_s"],
            info["excerpt_start_s"], info["schema_version"],
            info["encoder"], info["encoder_revision"],
            {**info.get("metadata", {}), "source_hash": info.get("source_hash")},
        )
    features.validate()
    return features


def parse_single_ts(text: str) -> tuple[bool, bool, float | None]:
    cleaned = text.strip().rstrip(" .,:;\n")
    if cleaned.upper() == "NONE":
        return True, True, None
    m = re.match(r"^(-?\d+(?:\.\d+)?)$", cleaned)
    if m:
        return True, False, float(m.group(1))
    m2 = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
    if m2:
        return False, False, float(m2.group(1))
    return False, False, None


def score_w50(pred_str: str, expected_str: str) -> tuple[bool, bool, bool]:
    _, exp_none, exp_val = parse_single_ts(expected_str)
    strict, pred_none, pred_val = parse_single_ts(pred_str)
    if exp_none:
        return pred_none, pred_none, strict
    exact = (pred_val is not None and exp_val is not None and abs(pred_val - exp_val) < 1e-6)
    w50 = (pred_val is not None and exp_val is not None and abs(pred_val - exp_val) <= 0.050 + 1e-6)
    return w50, exact, strict


def r1_format_for_task(task: str) -> str:
    if task in {"first_after", "last_before"}:
        filt_lbl = "AFTER_REF" if task == "first_after" else "BEFORE_REF"
        return f"BEATS: <comma-separated timestamps or NONE>\n{filt_lbl}: <comma-separated timestamps or NONE>\nANSWER: <single timestamp to two decimals or NONE>"
    if task in {"next_downbeat", "previous_downbeat"}:
        filt_lbl = "AFTER_REF" if task == "next_downbeat" else "BEFORE_REF"
        return f"DOWNBEATS: <comma-separated timestamps or NONE>\n{filt_lbl}: <comma-separated timestamps or NONE>\nANSWER: <single timestamp to two decimals or NONE>"
    return "DOWNBEATS: <comma-separated timestamps or NONE>\nANSWER: <single timestamp to two decimals or NONE>"


def run_text_panel(backbone, panel_path: Path, label: str, out_path: Path) -> dict:
    rows = read_jsonl(panel_path)
    device = backbone.embedding_layer.weight.device
    results = []
    t0 = time.perf_counter()
    with out_path.open("w") as f:
        for i, r in enumerate(rows):
            fmt = r1_format_for_task(r["task"])
            prompt = (
                f"Events in this excerpt (timestamp: B for beat, DB for downbeat; downbeats also count as beats):\n{r['event_text']}\n\n"
                f"Question: {r['question']}\n"
                f"Respond using ONLY this exact format (no extra explanation):\n{fmt}"
            )
            ids = backbone.chat_ids([{"role": "user", "content": prompt}], enable_thinking=False, add_generation_prompt=True).unsqueeze(0).to(device)
            embeds = backbone.embedding_layer(ids)
            attn = torch.ones_like(ids, dtype=torch.long)
            with torch.inference_mode():
                gen = qwen_generate(backbone, embeds, attention_mask=attn, max_new_tokens=200, do_sample=False)
            raw = gen["text"].strip()
            m_ans = re.search(r"ANSWER:\s*([^\n]+)", raw, re.IGNORECASE)
            ans_str = m_ans.group(1).strip() if m_ans else ""
            w50, exact, strict = score_w50(ans_str, r["expected_answer"])
            rec = {
                "index": r["index"], "recording_id": r["recording_id"], "duration_s": r["duration_s"],
                "task": r["task"], "expected_answer": r["expected_answer"],
                "raw_response": raw, "parsed_answer": ans_str,
                "within_50ms": bool(w50), "exact_match": bool(exact),
                "strict_valid": bool(m_ans and strict and gen["eos"]),
            }
            f.write(json.dumps(rec) + "\n")
            results.append(rec)
            if (i + 1) % 200 == 0 or (i + 1) == len(rows):
                print(f"[{label}] {i+1}/{len(rows)} w50={np.mean([x['within_50ms'] for x in results]):.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "n": len(results),
        "within_50ms": float(np.mean([x["within_50ms"] for x in results])),
        "exact_match": float(np.mean([x["exact_match"] for x in results])),
        "strict_valid": float(np.mean([x["strict_valid"] for x in results])),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    backbone = load_qwen(
        QWEN_PATH, revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        dtype="bfloat16", device_map="cuda:0", local_files_only=True,
    )
    backbone.freeze()
    device = backbone.embedding_layer.weight.device
    hidden_size = int(backbone.embedding_layer.weight.shape[1])

    summary = {}
    print("Running R1 on native Explore This joint event lists (600)...", flush=True)
    summary["native_R1"] = run_text_panel(backbone, NATIVE_PANEL, "native_R1", OUT_DIR / "transfer_native_R1.jsonl")
    print("Running R1 on O2-250 generated joint event lists (600)...", flush=True)
    summary["o2_text_R1"] = run_text_panel(backbone, O2_PANEL, "o2_text_R1", OUT_DIR / "transfer_o2_text_R1.jsonl")

    # Bounded zero-shot continuous pilot (100 rows from relational panel)
    print("Running bounded O2-250 continuous pilot (direct vs R1 on 100 rows)...", flush=True)
    adapter = FullResolutionRhythmAdapter(
        transformer_dim=1024, grid_dim=101, subgrid_dim=536,
        llm_dim=hidden_size, width=256, heads=8, layers=2,
    ).to(device)
    load_checkpoint(O2_250_CKPT, adapter=adapter, mode="weights_only", strict=True, map_location=device)
    adapter.eval()
    anchor_config = AnchorConfig(frame_rate_hz=50.0, decimals=2, coordinate_version="v2_crop_relative")
    model = BeatLLM(adapter, backbone, anchor_config, temporal_mode="explicit_anchor", anchor_embedding_mode="native")

    rel_rows = read_jsonl(REL_MANIFEST)[:100]
    cont_direct, cont_r1 = [], []
    with (OUT_DIR / "transfer_o2_continuous_pilot100.jsonl").open("w") as f:
        for i, r in enumerate(rel_rows):
            feat = load_feature_cache(r["feature_cache"], device=device)
            with torch.inference_mode():
                fl, ft, al, at = model.adapter_inputs(feat)
                musical = interleave_explicit_anchors(fl, ft, al, at, backbone.tokenizer, backbone.embedding_layer, anchor_config)

                # Direct QA
                q_ids = backbone.chat_ids([{"role": "user", "content": r["question"]}], enable_thinking=False, add_generation_prompt=True)
                inp_d = compose_question_embeddings(musical, q_ids, backbone.embedding_layer)
                gen_d = qwen_generate(backbone, inp_d, attention_mask=torch.ones(inp_d.shape[:2], dtype=torch.long, device=device), max_new_tokens=64, do_sample=False)
                wd, ed, sd = score_w50(gen_d["text"], r["target_response"])

                # Structured R1 (zero-shot)
                fmt = r1_format_for_task(r["task"])
                q_r1 = f"{r['question']}\nRespond using ONLY this exact format (no extra explanation):\n{fmt}"
                q_ids_r1 = backbone.chat_ids([{"role": "user", "content": q_r1}], enable_thinking=False, add_generation_prompt=True)
                inp_r1 = compose_question_embeddings(musical, q_ids_r1, backbone.embedding_layer)
                gen_r1 = qwen_generate(backbone, inp_r1, attention_mask=torch.ones(inp_r1.shape[:2], dtype=torch.long, device=device), max_new_tokens=200, do_sample=False)
                m_ans = re.search(r"ANSWER:\s*([^\n]+)", gen_r1["text"], re.IGNORECASE)
                ans_r1 = m_ans.group(1).strip() if m_ans else ""
                wr, er, sr = score_w50(ans_r1, r["target_response"])

            cont_direct.append(wd)
            cont_r1.append(wr)
            f.write(json.dumps({
                "index": i, "recording_id": r["recording_id"], "task": r["task"],
                "expected_answer": r["target_response"],
                "direct_response": gen_d["text"], "direct_w50": bool(wd),
                "r1_raw": gen_r1["text"], "r1_parsed": ans_r1, "r1_w50": bool(wr),
                "r1_strict_valid": bool(m_ans and sr and gen_r1["eos"]),
            }) + "\n")

    summary["o2_continuous_pilot100"] = {
        "n": 100,
        "direct_w50": float(np.mean(cont_direct)),
        "r1_zero_shot_w50": float(np.mean(cont_r1)),
        "r1_minus_direct": float(np.mean(cont_r1) - np.mean(cont_direct)),
    }
    (OUT_DIR / "phase4_transfer_summary.json").write_text(json.dumps(summary, indent=2))
    print("Transfer summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
