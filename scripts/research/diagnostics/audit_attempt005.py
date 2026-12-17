"""Read-only paired audit of sealed external3 results. No model or network calls."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/research"))
import run_attempt005 as run
from assess import answers
from study import OUT, REPORT, LABELS, INVALID, index, lines, read, sha


def macro_f1(cells):
    tp = cells.diagonal(axis1=-2, axis2=-1)
    denominator = cells.sum(-1) + cells.sum(-2)[..., :3]
    return (2 * tp / np.maximum(denominator, 1)).mean(-1)


def audit():
    report = REPORT / "attempt-005"
    run.verify_freeze(read(report / "freeze.json"))
    panel = OUT / "panels/external3/gold.jsonl"
    folder = OUT / "attempt-005/external3"
    base, final = (answers(folder / name) for name in ("baseline", "candidate"))
    if sha(panel.read_bytes()) != read(REPORT / "external.json")["batches"]["external3"]["gold"]:
        raise ValueError("External gold hash mismatch")
    gold = index(lines(panel))
    stage = folder / "candidate_work/stage1"
    first = run.eng.predictions_from_records(
        index(lines(stage / "records.jsonl")), read(stage / "routing.json"), use_forced=True
    )
    if not (gold.keys() == first.keys() == base.keys() == final.keys()):
        raise ValueError("Unpaired predictions")
    labels = [*LABELS, INVALID]
    rng = np.random.default_rng(42)
    deltas = []
    for source in ("anli", "proofwriter"):
        keys = [k for k, row in gold.items() if row["source"] == source]
        groups = sorted({gold[k]["group"] for k in keys})
        cells = np.zeros((len(groups), 2, 3, 4), dtype=np.int64)
        for k in keys:
            row = gold[k]
            for j, pred in enumerate((base, final)):
                cells[groups.index(row["group"]), j, labels.index(row["label"]), labels.index(pred[k])] += 1
        draws = rng.integers(len(groups), size=(2000, len(groups)))
        delta = np.diff(macro_f1(cells[draws].sum(axis=1)), axis=1).ravel()
        deltas.append(delta)
        print(source, "base/final F1", macro_f1(cells.sum(axis=0)), "delta CI", np.quantile(delta, [.025, .975]))
        print("base/first/final correct", [sum(p[k] == gold[k]["label"] for k in keys) for p in (base, first, final)])
        print("review fixes/errors", changes(keys, gold, first, final))
    print("mean delta CI", np.quantile(np.mean(deltas, axis=0), [.025, .975]))
    for invalid in (True, False):
        keys = [k for k in gold if (base[k] == INVALID) == invalid]
        print("baseline invalid", invalid, "n", len(keys), "fixes/errors", changes(keys, gold, base, final))


def changes(keys, gold, old, new):
    fixes = sum(old[k] != gold[k]["label"] == new[k] for k in keys)
    harms = sum(new[k] != gold[k]["label"] == old[k] for k in keys)
    return fixes, harms


if __name__ == "__main__":
    audit()
