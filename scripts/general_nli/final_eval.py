"""Freeze a general NLI method, create blinded inputs, and score a sealed answer file."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ab_factcheck.metrics import compute_metrics


RESULT = ROOT / "results/general_nli"
RUN = ROOT / "outputs/general_nli/final"
SOURCE = ROOT / "data/raw/benchmark_1209/data.jsonl"
SOURCE_HASH = "d11f6387d927c9205c4d7d702c7999d5934d9e5f9e4301aa6ca1e49cff994cfa"
LABELS = {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False) + "\n").encode()


def publish(path, data):
    """Publish once; an interrupted write never exposes partial data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file differs: {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.link(tmp.name, path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def rooted(name):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f"Expected a file within the project: {name}")
    return path


def identity(spec):
    includes = set(spec["files"]) | {"scripts/general_nli/final_eval.py", "results/general_nli/protocol.md",
                                     "src/ab_factcheck/metrics.py", "src/ab_factcheck/common.py"}
    if not spec.get("model") or not spec.get("inference") or not spec.get("external_evaluation"):
        raise ValueError("Candidate needs a model, inference settings, and external evaluation")
    return {"candidate": spec, "files_sha256": {k: sha(rooted(k).read_bytes()) for k in sorted(includes)},
            "source_sha256": SOURCE_HASH, "expected_n": 4407, "accuracy_min": .90, "macro_f1_min": .88}


def verify_selection(spec):
    selection = json.loads((RESULT / "selection.json").read_bytes())
    if selection != identity(selection["candidate"]):
        raise ValueError("Externally selected code or development records changed")
    chosen = selection["candidate"]
    if (spec["model"] != chosen["model"] or spec["inference"] != chosen["inference"]
            or not set(chosen["files"]) <= set(spec["files"])):
        raise ValueError("Method differs from the one selected before external confirmation")
    return selection


def freeze(spec):
    verify_selection(spec)
    from score_external import score as external_score
    report = rooted(spec["external_confirmation"]["report"])
    answers = rooted(spec["external_confirmation"]["predictions"])
    validation = external_score(RUN.parent / "public_panel/qual_gold.jsonl", answers)
    if validation != json.loads(report.read_bytes()) or validation["metrics"]["n"] != 144:
        raise ValueError("Qualification score does not match its complete answer file")
    frozen = identity(spec)
    frozen["selection_sha256"] = sha((RESULT / "selection.json").read_bytes())
    frozen["confirmation_sha256"] = sha(report.read_bytes())
    publish(RESULT / "freeze.json", encoded(frozen))


def verified_freeze():
    saved = json.loads((RESULT / "freeze.json").read_bytes())
    verify_selection(saved["candidate"])
    expected = identity(saved["candidate"])
    expected["selection_sha256"] = sha((RESULT / "selection.json").read_bytes())
    expected["confirmation_sha256"] = sha(rooted(saved["candidate"]["external_confirmation"]["report"]).read_bytes())
    if saved != expected:
        raise ValueError("Frozen identity mismatch")
    return saved


def source_rows(freeze):
    blob = SOURCE.read_bytes()
    if sha(blob) != freeze["source_sha256"]:
        raise ValueError("Target input hash mismatch")
    rows = [json.loads(s) for s in blob.splitlines()]
    if len(rows) != freeze["expected_n"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Invalid input count or duplicate ID")
    return rows


def blind_id(original_id):
    return sha(("general-nli-final-v1/" + original_id).encode())[:24]


def prepare():
    rows = source_rows(verified_freeze())
    blinded = [{"id": blind_id(r["id"]), "claim": r["claim"], "evidence": r["evidence"]} for r in rows]
    if len({r["id"] for r in blinded}) != len(rows):
        raise ValueError("Blind ID collision")
    blob = b"".join(encoded(r) for r in sorted(blinded, key=lambda r: r["id"]))
    publish(RUN / "input.jsonl", blob)
    publish(RESULT / "blind_input.json", encoded({"sha256": sha(blob), "n": len(rows)}))
    print("Blind rows", len(rows), "SHA-256", sha(blob))


def seal(path):
    freeze = verified_freeze()
    original = (RUN / "input.jsonl").read_bytes()
    if sha(original) != json.loads((RESULT / "blind_input.json").read_bytes())["sha256"]:
        raise ValueError("Blinded input has changed")
    expected = {json.loads(line)["id"] for line in original.splitlines()}
    rows = [json.loads(line) for line in Path(path).read_bytes().splitlines()]
    if len(rows) != freeze["expected_n"] or {r["id"] for r in rows} != expected:
        raise ValueError("The answer file must cover each blind ID exactly once")
    if any(r.get("predicted_label") not in LABELS | {"INVALID"} for r in rows):
        raise ValueError("Expected an explicit label or INVALID for every completed attempt")
    blob = b"".join(encoded({"id": r["id"], "predicted_label": r["predicted_label"]})
                    for r in sorted(rows, key=lambda r: r["id"]))
    publish(RESULT / "predictions.jsonl", blob)
    publish(RESULT / "prediction_seal.json", encoded({"sha256": sha(blob), "n": len(rows),
                                                      "freeze_sha256": sha((RESULT / "freeze.json").read_bytes())}))
    print("Sealed", len(rows), "predictions; SHA-256", sha(blob))


def score():
    freeze = verified_freeze()
    seal_record = json.loads((RESULT / "prediction_seal.json").read_bytes())
    blob = (RESULT / "predictions.jsonl").read_bytes()
    if sha(blob) != seal_record["sha256"] or sha((RESULT / "freeze.json").read_bytes()) != seal_record["freeze_sha256"]:
        raise ValueError("Sealed predictions or freeze changed")
    answers = {r["id"]: r["predicted_label"] for r in map(json.loads, blob.splitlines())}
    marked = []
    for r in source_rows(freeze):
        prediction = answers[blind_id(r["id"])]
        marked.append({"id": r["id"], "gold_label": r["label"], "predicted_label": prediction,
                       "batch": r["id"].split("_")[0], "parse_status": "ok" if prediction in LABELS else "invalid"})
    overall = compute_metrics(marked)
    batches = {b: compute_metrics([r for r in marked if r["batch"] == b]) for b in sorted({r["batch"] for r in marked})}
    passed = overall["accuracy"] >= freeze["accuracy_min"] and overall["macro_f1"] >= freeze["macro_f1_min"]
    publish(RESULT / "metrics.json", encoded({"overall": overall, "batches": batches, "passed": passed}))
    print(overall["correct"], "/", overall["n"], "accuracy", overall["accuracy"], "macro F1", overall["macro_f1"], "passed", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("select").add_argument("spec", type=Path)
    commands.add_parser("freeze").add_argument("spec", type=Path)
    commands.add_parser("prepare")
    commands.add_parser("seal").add_argument("predictions", type=Path)
    commands.add_parser("score")
    args = parser.parse_args()
    if args.command == "select":
        publish(RESULT / "selection.json", encoded(identity(json.loads(args.spec.read_bytes()))))
    elif args.command == "freeze":
        freeze(json.loads(args.spec.read_bytes()))
    elif args.command == "prepare":
        prepare()
    elif args.command == "seal":
        seal(args.predictions)
    else:
        score()
