"""Score frozen round-2 readers with the repository's three-way metrics."""

import argparse
import csv
import hashlib
import importlib
import json
import re
from collections import defaultdict
from pathlib import Path

from ab_factcheck.metrics import compute_metrics

from split import RESULT, RUN, ROOT, dump, read_raw


def lexical(claim, evidence):
    """Retrieve the most similar sentence and compare negation at high overlap."""
    stop = {"the", "a", "an", "in", "of", "by", "on", "to", "was", "is", "were", "has", "have", "had", "did", "not", "that"}
    def terms(s):
        return set(re.findall(r"\w+", s.lower())) - stop
    claim_terms = terms(claim)
    sentences = re.split(r"(?<=[.!?])\s+", evidence)
    best = max(sentences, key=lambda s: len(claim_terms & terms(s)))
    if not claim_terms or len(claim_terms & terms(best)) < 0.72 * len(claim_terms):
        return "NOT ENOUGH INFO"
    neg = r"\b(?:not|never)\b|n['’]t\b"
    mismatch = bool(re.search(neg, best, re.I)) != bool(re.search(neg, claim, re.I))
    return "REFUTES" if mismatch else "SUPPORTS"


READERS = {"lexical": lexical}


def reader(name):
    if name not in READERS:
        if name not in {"references", "sources", "worlds"}:
            raise ValueError(name)
        READERS[name] = importlib.import_module(name).predict
    return READERS[name]


def source_hashes(methods):
    paths = [Path(__file__), Path(__file__).with_name("split.py"), ROOT / "src/ab_factcheck/metrics.py", ROOT / "src/ab_factcheck/common.py", RESULT / "split.json"]
    paths.extend(Path(__file__).with_name(name + ".py") for name in methods if name != "lexical")
    paths.append(Path(__file__).with_name("predict.py"))
    return {p.resolve().relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def route(claim, evidence, methods):
    for method in methods:
        value = reader(method)(claim, evidence)
        if value is not None:
            return method, value
    return methods[-1], None


def measure(rows, methods):
    preds = []
    for row in rows:
        method, value = route(row["claim"], row["evidence"], methods)
        preds.append({"id": row["id"], "group": row["group"], "batch": row["id"].split("_")[0],
                      "mechanism": row["mechanism"], "method": method, "gold_label": row["label"],
                      "predicted_label": value or "INVALID", "parse_status": "ok" if value else "invalid"})
    return preds


def breakdown(preds, field):
    by_value = defaultdict(list)
    for r in preds:
        by_value[r[field]].append(r)
    return {key: compute_metrics(rows) for key, rows in sorted(by_value.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=["train", "dev", "confirm1", "confirm2"])
    parser.add_argument("name")
    parser.add_argument("methods", nargs="+", choices=["lexical","sources","worlds","references"])
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9_-]+", args.name):
        parser.error("invalid candidate name")
    partition = args.partition
    is_confirmation = partition.startswith("confirm")
    split = json.loads((RESULT / "split.json").read_text(encoding="utf-8"))
    freeze_path = RESULT / (partition + "_freeze.json")
    identity = {"name": args.name, "partition": partition, "methods": args.methods, "sha256": source_hashes(args.methods)}
    if args.freeze:
        if not is_confirmation or freeze_path.exists():
            parser.error("choose a fresh confirmation batch")
        if partition == "confirm2":
            first = list((RESULT / "confirm1").glob("*/metrics.json"))
            if len(first) != 1 or json.loads(first[0].read_text(encoding="utf-8"))["passed"]:
                parser.error("confirm2 is reserved for a failed first attempt")
        dump(freeze_path, identity)
        return
    if is_confirmation:
        if json.loads(freeze_path.read_text(encoding="utf-8")) != identity:
            parser.error("candidate differs from frozen specification")
        rows = [r for r in read_raw() if split["partition"][r["id"]] == partition]
    else:
        rows = [json.loads(line) for line in (RUN / (partition+".jsonl")).read_text(encoding="utf-8").splitlines()]
    preds = measure(rows, args.methods)
    metrics = compute_metrics(preds)
    gates = split["acceptance"]
    report = {"identity": identity, "overall": metrics, "batch": breakdown(preds,"batch"),
              "mechanism": breakdown(preds,"mechanism"), "routes": breakdown(preds,"method"),
              "passed": metrics["accuracy"] >= gates["accuracy_min"] and metrics["macro_f1"] >= gates["macro_f1_min"]}
    out = RESULT / partition / args.name
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "metrics.json", report)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0]))
        w.writeheader()
        w.writerows(preds)
    print(metrics["correct"], "/", metrics["n"], "accuracy", metrics["accuracy"], "macro F1", metrics["macro_f1"])
    print({k: (v["correct"], v["n"]) for k,v in report["mechanism"].items()})


if __name__ == "__main__":
    main()
