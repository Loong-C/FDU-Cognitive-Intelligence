"""Join independent predictions to external gold labels and report three-way NLI metrics."""

import argparse
import json
from pathlib import Path

from ab_factcheck.common import LABELS
from ab_factcheck.metrics import compute_metrics
from final_eval import encoded, publish, sha


def index(path):
    blob = path.read_bytes()
    rows = list(map(json.loads, blob.splitlines()))
    lookup = {r["id"]: r for r in rows}
    if len(rows) != len(lookup):
        raise ValueError(f"Duplicate IDs: {path}")
    return lookup, sha(blob)


def score(gold_path, answers_path, *, subset=False):
    gold, gold_hash = index(gold_path)
    preds, pred_hash = index(answers_path)
    if not preds or preds.keys() - gold.keys() or (not subset and preds.keys() != gold.keys()):
        raise ValueError("Gold/prediction coverage mismatch")
    rows = []
    for key, pred in preds.items():
        y = pred["predicted_label"]
        g = gold[key]["label"]
        if g not in LABELS:
            raise ValueError("Unexpected external gold label")
        rows.append({"gold_label": g, "predicted_label": y, "parse_status": "ok" if y in LABELS else "invalid"})
    return {"metrics": compute_metrics(rows), "gold_sha256": gold_hash, "prediction_sha256": pred_hash}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gold", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--subset", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = score(a.gold, a.predictions, subset=a.subset)
    if a.output:
        publish(a.output, encoded(report))
    m = report["metrics"]
    print(m["correct"], "/", m["n"], "accuracy", m["accuracy"], "macro F1", m["macro_f1"])
