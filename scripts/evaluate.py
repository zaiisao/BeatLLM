"""Generate predictions and score one explicit manifest under a frozen config."""
import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

from beatllm.config import load_config
from beatllm.data import MusicQA
from scripts.inference import predict
from scripts.metrics import qa_scores, tracking_scores
from beatllm.model import load_model
from beatllm.tasks import TRACKING


def evaluate(config, manifest, output):
    dataset = MusicQA(config["data"]["root"], config["encoder"]["name"], manifest)
    model = load_model(config)
    scores = defaultdict(lambda: defaultdict(list))
    excluded = defaultdict(int)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        for row in dataset:
            result = predict(model, row["spect"], row["question"], row["task"],
                             **config.get("inference", {}))
            if row["task"] in TRACKING:
                metrics = tracking_scores(result["events"], row["beats"], row["downbeats"], row["task"])
                for kind, tolerances in metrics.items():
                    if tolerances is None:
                        excluded[f"{row['task']}/{kind}"] += 1
                        continue
                    for ms, values in tolerances.items():
                        for key, value in values.items():
                            if value is not None:
                                scores[f"{row['task']}/{kind}/{ms}ms/{key}"][row["recording_id"]].append(value)
                        scores[f"{row['task']}/{kind}/strict_F{ms}"][row["recording_id"]].append(
                            values["f1"] if result["strict_valid"] else 0.)
            else:
                metrics = qa_scores(row["task"], row["answer"], result["text"])
                for key, value in metrics.items():
                    if value is not None:
                        scores[f"{row['task']}/{key}"][row["recording_id"]].append(float(value))
            record = {k:v for k,v in row.items() if k != "spect"}
            stream.write(json.dumps(dict(record=record, prediction=result, scores=metrics)) + "\n")
            stream.flush()
    summary = {k: {"recording_macro": float(np.mean([np.mean(v) for v in groups.values()])),
                   "recordings": len(groups), "examples": sum(map(len, groups.values()))}
               for k, groups in scores.items()}
    summary["excluded_examples"] = dict(excluded)
    with output.with_suffix(".summary.json").open("x") as stream:
        stream.write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("manifest")
    parser.add_argument("output")
    args = parser.parse_args()
    evaluate(load_config(args.config), args.manifest, args.output)
