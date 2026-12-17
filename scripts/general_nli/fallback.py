"""Keep each valid primary answer and fill format failures with a constrained judge."""

import argparse
import json
from pathlib import Path

from final_eval import LABELS, encoded, publish, sha


def read_predictions(path):
    blob = path.read_bytes()
    records = {}
    for line in blob.splitlines():
        row = json.loads(line)
        if row["id"] in records or row["predicted_label"] not in LABELS | {"INVALID"}:
            raise ValueError("Duplicate ID or unknown prediction label")
        records[row["id"]] = row["predicted_label"]
    return records, sha(blob)


def combine(primary, forced, output, *, development_subset=False):
    first, first_hash = read_predictions(primary)
    second, second_hash = read_predictions(forced)
    if not first or not first.keys() <= second.keys() or (not development_subset and first.keys() != second.keys()):
        raise ValueError("Incomplete or mismatched answer files")
    fallback = [key for key, label in first.items() if label == "INVALID"]
    rows = [{"id":key, "predicted_label":second[key] if label == "INVALID" else label}
            for key, label in first.items()]
    publish(output / "predictions.jsonl", b"".join(map(encoded, rows)))
    publish(output / "routes.json", encoded({"n":len(first), "fallback":len(fallback),
            "primary_sha256":first_hash, "forced_sha256":second_hash}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("primary", "forced", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--development-subset", action="store_true")
    args = parser.parse_args()
    combine(args.primary, args.forced, args.output, development_subset=args.development_subset)
