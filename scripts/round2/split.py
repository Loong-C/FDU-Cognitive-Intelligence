"""Prepare the second-round development data and an outcome-blind split manifest."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/benchmark_1209/data.jsonl"
RUN = ROOT / "outputs/benchmark_1209"
RESULT = ROOT / "results/benchmark_1209"
EXPECTED = "d11f6387d927c9205c4d7d702c7999d5934d9e5f9e4301aa6ca1e49cff994cfa"


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def read_raw():
    raw = RAW.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Unexpected round-2 input")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate row ID")
    return rows


def allocate(rows):
    # Link groups that share provenance or exact evidence before ordering components.
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in rows:
        group = ("group", row["group"])
        for key in ("source_title", "orig_id", "evidence"):
            if row.get(key):
                parent[find((key, row[key].strip()))] = find(group)
    components = defaultdict(list)
    for row in rows:
        components[find(("group", row["group"]))].append(row)
    strata = defaultdict(list)
    for component in components.values():
        batches = {r["id"].split("_")[0] for r in component}
        if len(batches) != 1:
            raise ValueError("Component spans batches")
        group_key = "\0".join(sorted({r["group"] for r in component}))
        rank = hashlib.sha256(("round2-group-v1:42:" + group_key).encode()).hexdigest()
        strata[batches.pop()].append((rank, component))
    splits = {}
    counts = {}
    for batch, items in sorted(strata.items()):
        items.sort(key=lambda pair: pair[0])
        n = len(items)
        counts[batch] = Counter()
        for i, (_, component) in enumerate(items):
            part = next(part for stop, part in [(0.55, "train"), (0.70, "dev"), (0.85, "confirm1"), (1, "confirm2")] if i < round(n * stop))
            counts[batch][part] += 1
            splits.update({r["id"]: part for r in component})
    return splits, counts


def main():
    rows = read_raw()
    splits, counts = allocate(rows)
    protocol = {
        "raw_sha256": EXPECTED,
        "protocol": "Components link shared group, source_title, nonempty orig_id or exact stripped evidence. Order by seeded group-name digest in each batch. Assign 55/15/15/15 percent of components by cumulative rounding. Selection does not use outcomes.",
        "acceptance": {"accuracy_min": 0.90, "macro_f1_min": 0.88, "invalid_counts_as_incorrect": True},
        "confirmation": "Freeze candidate before confirm1. If both thresholds pass, keep confirm2 sealed. If confirm1 fails, disclose that attempt and permit one new frozen candidate on confirm2 only.",
        "component_counts": counts, "row_counts": Counter(splits.values()), "partition": splits,
    }
    output = RESULT / "split.json"
    if output.exists() and json.loads(output.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Refusing to change a frozen partition")
    dump(output, protocol)
    RUN.mkdir(parents=True, exist_ok=True)
    for part in ("train", "dev"):
        with (RUN / (part + ".jsonl")).open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                if splits[row["id"]] == part:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(protocol["row_counts"], counts)


if __name__ == "__main__":
    main()
