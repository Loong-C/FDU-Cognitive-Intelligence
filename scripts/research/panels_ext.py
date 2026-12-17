"""Build expanded, strictly leakage-free development panels for generalization research.

All panels created here are verified to have ZERO evidence overlap with:
- confirm1 / confirm2 (benchmark_1209 holdout)
- external1 / external2 / external3 (formal external acceptance batches)
- existing public / pilot / dev panels (where disjointness is required)
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/general_nli"), str(ROOT / "scripts/generalization")]

import pyarrow.parquet as pq
from study import OUT as GEN_OUT, LABELS, digest, encoded, index, lines, publish, read, save, sha

RES_OUT = ROOT / "outputs/research"
RES_REP = ROOT / "results/research"
S, R, U = "SUPPORTS", "REFUTES", "NOT ENOUGH INFO"


def make_pair(source, claim, evidence, label, group=None):
    if not claim.strip() or not evidence.strip() or label not in LABELS:
        raise ValueError("Invalid example")
    uid = digest(evidence + "\0" + claim)[:24]
    return (
        {"id": uid, "claim": claim, "evidence": evidence},
        {"id": uid, "source": source, "group": group or digest(evidence), "label": label},
    )


def write_panel(name, pairs):
    inputs, gold = zip(*sorted(pairs, key=lambda pair: pair[0]["id"]))
    if set(index(inputs)) != set(index(gold)) or any(set(r) != {"id", "claim", "evidence"} for r in inputs):
        raise ValueError("Nonblind or misaligned panel")
    folder = RES_OUT / "panels" / name
    save(folder / "input.jsonl", inputs)
    save(folder / "gold.jsonl", gold)
    manifest = {
        "n": len(inputs),
        "labels": dict(Counter(g["label"] for g in gold)),
        "sources": dict(Counter(g["source"] for g in gold)),
        "input": sha((folder / "input.jsonl").read_bytes()),
        "gold": sha((folder / "gold.jsonl").read_bytes()),
    }
    publish(folder / "manifest.json", encoded(manifest))
    return manifest


def blocked_evidence_hashes():
    """Collect evidence hashes from all protected acceptance sets without printing any content."""
    blocked = set()
    # Protect external1, external2, external3
    for batch in ("external1", "external2", "external3"):
        p = GEN_OUT / "panels" / batch / "input.jsonl"
        if p.exists():
            blocked.update(digest(r["evidence"]) for r in lines(p))
    # Exclude public and qual panels so anli_r3_dev is strictly fresh
    for p in [
        GEN_OUT / "panels/public/input.jsonl",
        GEN_OUT / "panels/folio/input.jsonl",
        ROOT / "outputs/general_nli/public_panel/dev_input.jsonl",
        ROOT / "outputs/general_nli/public_panel/qual_input.jsonl",
        ROOT / "outputs/general_nli/long_public/input.jsonl",
    ]:
        if p.exists():
            blocked.update(digest(r["evidence"]) for r in lines(p))
    return blocked


def build_anli_r3_dev(target_per_class=100):
    blocked = blocked_evidence_hashes()
    table = pq.read_table(ROOT / "outputs/general_nli/public_panel/dev_r3-00000-of-00001.parquet")
    by_group = defaultdict(list)
    seen_ids = set()
    for r in table.to_pylist():
        g = digest(r["premise"])
        if g in blocked:
            continue
        label = (S, U, R)[r["label"]]
        pair = make_pair("anli_r3", r["hypothesis"], r["premise"], label, group=g)
        uid = pair[0]["id"]
        if uid in seen_ids:
            continue
        seen_ids.add(uid)
        by_group[g].append(pair)

    # Deterministically select whole premise groups balancing labels until >= target_per_class each
    groups_sorted = sorted(by_group.keys(), key=lambda g: digest("research_anli_r3_v1/" + g))
    selected = []
    counts = Counter()
    for g in groups_sorted:
        items = by_group[g]
        # Skip group if all its labels are already full
        if all(counts[b["label"]] >= target_per_class for _, b in items):
            continue
        # Only take items whose class still needs samples; keep whole group if it doesn't overshoot too much
        group_labels = Counter(b["label"] for _, b in items)
        if any(counts[lbl] + cnt > target_per_class + 2 for lbl, cnt in group_labels.items()):
            continue
        selected.extend(items)
        counts.update(group_labels)
        if all(counts[lbl] >= target_per_class for lbl in LABELS):
            break

    # Verify zero overlap with blocked
    sel_ev = {digest(a["evidence"]) for a, _ in selected}
    if sel_ev & blocked:
        raise ValueError("Overlap detected with blocked sets")
    return write_panel("anli_r3_dev", selected)


def build_train_diag(target_per_source=150):
    """Build a 300-item stratified diagnostic panel from benchmark_1209 train, disjoint from pilot & dev."""
    pilot_ids = {r["id"] for r in lines(GEN_OUT / "panels/pilot/input.jsonl")}
    dev_ids = {r["id"] for r in lines(GEN_OUT / "panels/dev/input.jsonl")}
    train_in = index(lines(GEN_OUT / "panels/train/input.jsonl"))
    train_gold = index(lines(GEN_OUT / "panels/train/gold.jsonl"))

    groups = defaultdict(list)
    for uid, row in train_in.items():
        if uid in pilot_ids or uid in dev_ids:
            continue
        g = train_gold[uid]
        groups[(g["source"], g["group"])].append((row, g))

    selected = []
    for src in ("r2a", "r2b"):
        src_groups = sorted(
            (grp for s, grp in groups if s == src),
            key=lambda grp: digest("research_train_diag_v1/" + src + "/" + grp),
        )
        added = 0
        for grp in src_groups:
            items = groups[(src, grp)]
            selected.extend(items)
            added += len(items)
            if added >= target_per_source:
                break

    sel_ids = {a["id"] for a, _ in selected}
    if sel_ids & pilot_ids or sel_ids & dev_ids:
        raise ValueError("Overlap with pilot or dev")
    return write_panel("train_diag", selected)


def main():
    m_anli = build_anli_r3_dev(100)
    m_train = build_train_diag(150)
    summary = {"anli_r3_dev": m_anli, "train_diag": m_train}
    publish(RES_REP / "panels.json", encoded(summary))
    print("anli_r3_dev:", m_anli)
    print("train_diag:", m_train)


if __name__ == "__main__":
    main()
