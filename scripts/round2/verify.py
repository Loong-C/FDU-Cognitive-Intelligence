"""Independently audit holdout membership, predictions and a paired baseline."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from statistics import mean

from evaluate import lexical
from split import RESULT, dump, read_raw


LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")


def score(pairs):
    cells = Counter(pairs)
    hits = sum(cells[label, label] for label in LABELS)
    f1s = []
    for label in LABELS:
        actual = sum(n for (a, _), n in cells.items() if a == label)
        predicted = sum(n for (_, p), n in cells.items() if p == label)
        f1s.append(2 * cells[label, label] / (actual + predicted) if actual + predicted else 0.0)
    return hits, hits / len(pairs), mean(f1s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=["confirm1", "confirm2"])
    args = parser.parse_args()
    part = args.partition
    spec = json.loads((RESULT / (part + "_freeze.json")).read_text(encoding="utf-8"))
    path = RESULT / part / spec["name"]
    split = json.loads((RESULT / "split.json").read_text(encoding="utf-8"))["partition"]
    rows = read_raw()
    assert set(split) == {r["id"] for r in rows}
    crossed = {}
    for field in ("group", "source_title", "orig_id", "evidence", "claim+evidence"):
        assignment = defaultdict(set)
        for r in rows:
            key = (r["claim"].strip(), r["evidence"].strip()) if field == "claim+evidence" else r.get(field)
            if key:
                assignment[key.strip() if isinstance(key, str) else key].add(split[r["id"]])
        crossed[field] = sum(len(parts) > 1 for parts in assignment.values())
    assert not any(crossed.values()), crossed
    test = {r["id"]: r for r in rows if split[r["id"]] == part}
    with (path / "predictions.csv").open(encoding="utf-8", newline="") as f:
        predictions = list(csv.DictReader(f))
    assert len(predictions) == len(test) and {p["id"] for p in predictions} == set(test)
    pairs, baseline_pairs = [], []
    strata = defaultdict(lambda: defaultdict(list))
    improved = harmed = 0
    for pred in predictions:
        r = test[pred["id"]]
        gold = r["label"]
        assert gold == pred["gold_label"] and r["group"] == pred["group"]
        label = pred["predicted_label"]
        base = lexical(r["claim"], r["evidence"])
        baseline_pairs.append((gold, base))
        pairs.append((gold, label))
        improved += base != gold and label == gold
        harmed += base == gold and label != gold
        strata[pred["batch"]][r.get("source_title") or r["group"]].append((gold, label))
    counts = [list(groups.values()) for groups in strata.values()]
    rng = random.Random(42)
    replicates = []
    for _ in range(2000):
        sample = [pair for groups in counts for cluster in rng.choices(groups, k=len(groups)) for pair in cluster]
        replicates.append(score(sample))
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))["overall"]
    hits, accuracy, f1 = score(pairs)
    assert hits == metrics["correct"] and abs(f1 - metrics["macro_f1"]) < 1e-12 and accuracy == metrics["accuracy"]
    bh, ba, bf = score(baseline_pairs)
    def interval(i):
        values = sorted(r[i] for r in replicates)
        return [values[49], values[1949]]
    report = {"cross_partition_overlaps": crossed, "predicted": len(test), "correct": hits,
              "accuracy": accuracy, "macro_f1": f1, "baseline": {"correct": bh, "accuracy": ba, "macro_f1": bf},
              "improved": improved, "harmed": harmed, "bootstrap_replicates": 2000,
              "bootstrap_units_by_batch": {b: len(g) for b,g in strata.items()},
              "accuracy_ci95": interval(1), "macro_f1_ci95": interval(2)}
    dump(path / "audit.json", report)
    print(report)


if __name__ == "__main__":
    main()
