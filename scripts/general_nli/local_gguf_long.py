"""Run the verified local GGUF candidate on the 48 public ConTRoL development pairs."""

from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path

import local_gguf as base
from ab_factcheck.metrics import compute_metrics
from score_external import index, score


PANEL = base.ROOT / "outputs/general_nli/long_public"
OUT = base.OUT / "public-long"
MANIFEST_SHA = "71c32f676792adc5bef56bfbaab695c21f786cfd80c2c11558fb0df6aa232055"
METHOD_SHA = "350dc300b189b91b48d722b2991de044dc016718850cc40a90190844c2fa86c7"


def checked(path, expected):
    data = path.read_bytes()
    if base.sha(data) != expected:
        raise ValueError(f"Frozen file differs: {path.name}")
    return data


def three_sources():
    short = base.OUT / "public-dev"
    previous = json.loads((short / "report.json").read_bytes())
    grouped = defaultdict(list)
    for panel, gold_file, predictions, expected in [
        ("short", base.PANEL / "dev_gold.jsonl", short / "predictions.jsonl", 144),
        ("long", PANEL / "gold.jsonl", OUT / "predictions.jsonl", 48),
    ]:
        gold, gold_sha = index(gold_file)
        preds, pred_sha = index(predictions)
        if len(preds) != expected or preds.keys() != gold.keys():
            raise ValueError("Incomplete public source coverage")
        if panel == "short" and (gold_sha, pred_sha) != (previous["gold_sha256"], previous["prediction_sha256"]):
            raise ValueError("Short panel differs from the completed run")
        for key, row in gold.items():
            prediction = preds[key]["predicted_label"]
            grouped[row["source"] if panel == "short" else "control"].append({
                "gold_label": row["label"], "predicted_label": prediction,
                "parse_status": "ok" if prediction in base.LABELS else "invalid"})
    if {key: len(rows) for key, rows in grouped.items()} != {"anli": 72, "wanli": 72, "control": 48}:
        raise ValueError("Unexpected number of development items by source")
    return {"per_source": {k: compute_metrics(v) for k, v in grouped.items()},
            "pooled": compute_metrics([row for group in grouped.values() for row in group])}


def main():
    manifest = json.loads(checked(PANEL / "manifest.json", MANIFEST_SHA))
    digests = manifest["sha256"]
    checked(PANEL / "provenance.jsonl", digests["provenance.jsonl"])
    rows = list(map(json.loads, checked(PANEL / "input.jsonl", digests["input.jsonl"]).splitlines()))
    if len(rows) != manifest["rows"] or len(rows) != 48 or any(set(r) != {"id", "claim", "evidence"} for r in rows):
        raise ValueError("Expected the verified 48-item ConTRoL development input")
    with base.exclusive(base.OUT / "runtime.lock"):
        method = json.loads(checked(base.OUT / "method.json", METHOD_SHA))
        if method != base.identity():
            raise ValueError("Current model, backend or method differs from the short public run")
        cached = all((OUT / "receipts" / f"{i:04d}.json").is_file() for i in range(len(rows)))
        with (nullcontext(("cached", None)) if cached else base.server()) as (session, generate):
            records = base.evaluate(rows, OUT, session, generate, method)
        checked(PANEL / "gold.jsonl", digests["gold.jsonl"])
        report = score(PANEL / "gold.jsonl", OUT / "predictions.jsonl")
        report.update(panel="ConTRoL development", input_sha256=digests["input.jsonl"], manifest_sha256=MANIFEST_SHA,
                      method_sha256=METHOD_SHA, entry_sha256=base.digest(Path(__file__)),
                      performance=base.performance(records), three_public_sources=three_sources())
        base.publish(OUT / "report.json", base.encoded(report))
        for name, m in report["three_public_sources"]["per_source"].items():
            print(f"{name}: {m['correct']}/{m['n']}  macro F1 {m['macro_f1']:.4f}")
        print("Pooled:", report["three_public_sources"]["pooled"]["accuracy"], flush=True)


if __name__ == "__main__":
    main()
