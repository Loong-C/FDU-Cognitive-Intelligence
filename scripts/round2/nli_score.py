"""Verify development prediction IDs and recompute the local NLI comparisons."""
from collections import Counter
import hashlib
import json
from pathlib import Path


LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")


def metrics(rows):
    counts = Counter((truth, prediction) for _, truth, prediction in rows)
    f1 = []
    for label in LABELS:
        denominator = sum(n * ((truth == label) + (prediction == label))
                          for (truth, prediction), n in counts.items())
        f1.append(2 * counts[label, label] / denominator if denominator else 0)
    correct = sum(counts[label, label] for label in LABELS)
    return {"correct": correct, "total": len(rows), "accuracy": correct / len(rows),
            "macro_f1": sum(f1) / len(LABELS)}


def main():
    root = Path(__file__).resolve().parents[2] / "outputs/benchmark_1209"
    data = (root / "dev.jsonl").read_bytes()
    gold = {r["id"]: r["label"] for r in map(json.loads, data.splitlines())}
    summary = {"development_sha256": hashlib.sha256(data).hexdigest(), "methods": {}}
    for subdir in ("local-sample-4", "local-sample-10000", "deberta-dev"):
        for file in sorted((root / "nli" / subdir).glob("*.jsonl")):
            blob = file.read_bytes()
            predictions = list(map(json.loads, blob.splitlines()))
            ids = {p["id"] for p in predictions}
            if len(ids) != len(predictions) or ids - gold.keys():
                raise ValueError(f"Invalid prediction IDs in {file}")
            if subdir != "local-sample-4" and ids != gold.keys():
                raise ValueError(f"Incomplete development run in {file}")
            if any(p["prediction"] not in LABELS for p in predictions):
                raise ValueError(f"Invalid prediction label in {file}")
            rows = [(p["id"], gold[p["id"]], p["prediction"]) for p in predictions]
            summary["methods"][f"{subdir}/{file.stem}"] = {
                "sha256": hashlib.sha256(blob).hexdigest(), "all": metrics(rows),
                **{cohort: metrics([r for r in rows if r[0].startswith(cohort)])
                   for cohort in ("r2a", "r2b")}}
    (root / "nli" / "scores.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, method in summary["methods"].items():
        print(name, method["all"])


if __name__ == "__main__":
    main()
