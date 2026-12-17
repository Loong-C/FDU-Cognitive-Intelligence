"""Report separate external development scores for ANLI, WANLI and ConTRoL."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ab_factcheck.common import LABELS
from ab_factcheck.metrics import compute_metrics
from final_eval import RUN, encoded, publish
from score_external import index


def per_source(gold_path, prediction_path, default_source):
    gold, gold_digest = index(gold_path)
    predictions, prediction_digest = index(prediction_path)
    if predictions.keys() != gold.keys():
        raise ValueError("Expected complete predictions for the external panel")
    groups = defaultdict(list)
    for key, row in gold.items():
        label = predictions[key]["predicted_label"]
        groups[row.get("source", default_source)].append({
            "gold_label":row["label"], "predicted_label":label,
            "parse_status":"ok" if label in LABELS else "invalid",
        })
    return {source:compute_metrics(rows) for source,rows in groups.items()}, {
        "gold_sha256":gold_digest, "predictions_sha256":prediction_digest}


def measure(short, long=None):
    base = RUN.parent
    metrics, short_hash = per_source(base / "public_panel/dev_gold.jsonl", short, None)
    digests = {"short":short_hash}
    if long is not None:
        other, digests["long"] = per_source(base / "long_public/gold.jsonl", long, "control")
        if set(metrics) & set(other):
            raise ValueError("The long and short panels share a source name")
        metrics.update(other)
    return {"sources":metrics, "mean_source_macro_f1":mean(m["macro_f1"] for m in metrics.values()),
            "mean_source_accuracy":mean(m["accuracy"] for m in metrics.values()), "files":digests}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short", type=Path)
    parser.add_argument("--long", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = measure(args.short, args.long)
    if args.output:
        publish(args.output, encoded(report))
    for name, metrics in report["sources"].items():
        print(name, metrics["correct"], "/", metrics["n"], "macro F1", round(metrics["macro_f1"], 4))
    print("Mean source macro F1", round(report["mean_source_macro_f1"], 4))
