"""Attempt 002. An independent review can reverse only a decisive first reading.

Use the archived first run verbatim. This program lives outside the first run's
source directory so its original freeze stays verifiable.
"""
import argparse
from pathlib import Path
import sys

SELF = Path(__file__).resolve()
sys.path.insert(0, str(SELF.parent / "generalization"))
from study import (OLD, ROOT, REPORT, OUT, INVALID, lines, index, sha, publish,
                   encoded, read, gate)
from assess import (answers, seal, external_score, project_score, public_baseline)
from policy import (BASE, FALLBACK, REVIEW, VERIFIER, AUX, NEUTRAL, apply,
                    compare_dev, route)

RUN = OUT / "attempt-002"
RESULT = REPORT / "attempt-002"
PREVIOUS = REPORT / "attempt-001"
PILOT = "audit-1536-1-ground"
FACTORS = (1, 2, 3, 4)


def limit(size, factor):
    if factor not in FACTORS or size < 0:
        raise ValueError("Invalid budget")
    return min(REVIEW["budget"], 512 + factor * size)


def lengths(rows):
    from budgeted_judge import load_tokenizer, TOKENIZER_DIR
    tok, _ = load_tokenizer(TOKENIZER_DIR)
    return {k: len(tok.encode(x["evidence"], add_special_tokens=False))
            for k, x in rows.items()}


def verified_details(folders):
    """Reparse receipt metadata. Match each response to the sealed first-pass review."""
    from ssh_judge import extract
    out = {}
    for folder in folders:
        for path in sorted((folder / "receipts").glob("*.json")):
            for r in read(path):
                key, suffix = r["id"].rsplit("_", 1)
                if suffix != "0" or key in out:
                    raise ValueError("Requires one review window per item")
                out[key] = (extract(r, "audit"), r["completion_tokens"])
    return out


def check_labels(details, predictions):
    if {k: v[0] for k, v in details.items()} != predictions:
        raise ValueError("Review receipt differs from sealed prediction")


def checked_review(details, sizes, factor):
    return {k:label if length <= limit(sizes[k], factor) else INVALID
            for k, (label, length) in details.items()}


def development(name):
    if name not in ("pilot", "dev", "public"):
        raise ValueError("Only development panels may be inspected")
    folder = OUT / "runs" / name
    panel = OUT / "panels" / name
    rows = index(lines(panel / "input.jsonl"))
    gold = index(lines(panel / "gold.jsonl"))
    if set(rows) != set(gold):
        raise ValueError("Mismatched development panel")
    base = public_baseline() if name == "public" else {
        r["id"]: r["predicted_label"] for r in lines(OLD / "predictions.jsonl")
        if r["id"] in rows}
    ground = answers(folder / AUX)
    tag = PILOT if name == "pilot" else VERIFIER
    details = verified_details([folder / tag / "primary"])
    if set(details) != set(rows):
        raise ValueError("Review coverage")
    if name != "pilot":
        check_labels(details, answers(folder / tag))
    sizes = lengths(rows)
    results = {}
    for factor in FACTORS:
        limited = checked_review(details, sizes, factor)
        stats = compare_dev(name, limited, ground, base, gold)
        method = stats["both"]
        prior = apply(base, ground, {k:v[0] for k,v in details.items()}, "refutation")
        now = apply(base, ground, limited, "both")
        method["corrected_vs_first"] = sum(prior[k] != g["label"] == now[k] for k,g in gold.items())
        method["lost_vs_first"] = sum(prior[k] == g["label"] != now[k] for k,g in gold.items())
        results[str(factor)] = method
    data = dict(baseline=stats["baseline"], candidates=results)
    publish(REPORT / "dev" / name / "adaptive.json", encoded(data))
    return data


def select(dev, public):
    def average(m):
        return sum(m[s]["macro_f1"] for s in ("anli", "control", "wanli")) / 3
    scores = {}
    for factor in FACTORS:
        m = dev["candidates"][str(factor)]["overall"]
        external = average(public["candidates"][str(factor)])
        if gate(m) and external >= average(public["baseline"]) - .02:
            scores[factor] = (m["accuracy"] + m["macro_f1"] + external) / 3
    if not scores:
        raise ValueError("No qualifying development candidate")
    # All four policies use exactly the same calls and token budgets.
    return max(scores, key=lambda f: (scores[f], -f))


def paths_digest(paths):
    return {str(p.relative_to(ROOT).as_posix()):sha(p.read_bytes()) for p in paths}


def freeze():
    import validate
    first = read(PREVIOUS / "freeze.json")
    validate.verify(first)
    if (read(PREVIOUS / "outcome.json")["pass"] or first["rule"] != "refutation"
            or (PREVIOUS / "external-slot.json").exists()):
        raise ValueError("Unexpected first attempt")
    dev, public, pilot = [development(s) for s in ("dev", "public", "pilot")]
    factor = select(dev, public)
    for name, data in (("dev", dev), ("public", public), ("pilot", pilot)):
        m = data["candidates"][str(factor)]
        print(name, factor, m["overall"]["correct"], m["overall"]["macro_f1"],
              m["corrected_vs_first"], m["lost_vs_first"], flush=True)
    files = [SELF, PREVIOUS / "freeze.json", PREVIOUS / "project.json",
             PREVIOUS / "outcome.json", OLD / "predictions.jsonl",
             OUT / "attempt-001/project/seal.json", RESULT / "protocol.md"]
    for name in ("dev", "public", "pilot"):
        files.append(REPORT / "dev" / name / "adaptive.json")
        tag = PILOT if name == "pilot" else VERIFIER
        files.extend((OUT / "runs" / name / tag / "primary/receipts").glob("*.json"))
    files.extend((OUT / "attempt-001/project/review").glob("block-*/receipts/*.json"))
    files.extend((OUT / "attempt-001/project/review").glob("block-*/seal.json"))
    files.extend((OUT / "attempt-001/project/recovery").glob("block-*/seal.json"))
    identity = dict(attempt=2, code=validate.code_hashes(), model=first["model"],
                    baseline=first["baseline"], primary=BASE, recovery=FALLBACK,
                    review=REVIEW, rule="both", factor=factor, evidence=paths_digest(files),
                    cutoff="min(1536, 512 + factor * evidence_tokens)")
    if identity["evidence"]["results/general_nli/predictions.jsonl"] != first["baseline"]:
        raise ValueError("Baseline changed")
    publish(RESULT / "freeze.json", encoded(identity))
    return identity


def blocks(folder):
    found = {}
    for f in sorted(folder.glob("block-*")):
        part = answers(f)
        if part.keys() & found.keys():
            raise ValueError("Duplicate block")
        found.update(part)
    return found


def previous(rows, base):
    from validate import archived_review
    first = OUT / "attempt-001/project"
    saved = answers(first)
    recovery = archived_review(AUX, rows)
    reviews = archived_review(VERIFIER, rows)
    details = {}
    folders = [OUT / "runs/dev" / VERIFIER / "primary",
               OUT / "runs/pilot" / PILOT / "primary"]
    folders.extend((first / "review").glob("block-*"))
    details.update(verified_details(folders))
    for group, cache in (("recovery",recovery), ("review",reviews)):
        fresh = blocks(first / group)
        if cache.keys() & fresh.keys():
            raise ValueError("Duplicate prior item")
        cache.update(fresh)
    check_labels(details, reviews)
    if apply(base, recovery, reviews, "refutation") != saved:
        raise ValueError("Cannot reproduce first attempt")
    return recovery, details


def predict(identity, rows, base, devices, dest, reuse=False):
    from validate import stage, verify
    if rows.keys() != base.keys():
        raise ValueError("Primary coverage error")
    recover_ids, check_ids = route(base, "both")
    recover, details = previous(rows, base) if reuse else ({}, {})
    additional = {k:rows[k] for k in check_ids if k not in details}
    need = {k:rows[k] for k in recover_ids if k not in recover}
    print("Recovery pending", len(need), "review pending", len(additional), flush=True)
    recover.update(stage(need, FALLBACK, devices, dest/"recovery"))
    new = stage(additional, REVIEW, devices, dest/"review")
    observed = verified_details((dest / "review").glob("block-*"))
    check_labels(observed, new)
    details.update(observed)
    checked = checked_review({k:details[k] for k in check_ids}, lengths(rows), identity["factor"])
    verify(identity)
    seal(dest, apply(base, recover, checked, "both"), rows)


def run(devices):
    from validate import scan, verify, stage
    if (RESULT / "outcome.json").exists():
        print("Already evaluated", read(RESULT / "outcome.json"))
        return
    identity = freeze()
    verify(identity)
    project = RUN / "project"
    if not (project / "seal.json").exists():
        rows = scan(ROOT / "outputs/general_nli/final/input.jsonl",
                    read(OLD / "blind_input.json")["sha256"])
        base = {k:r["predicted_label"] for k,r in index(lines(OLD / "predictions.jsonl")).items()}
        if len(rows) != 4407:
            raise ValueError("Wrong panel size")
        predict(identity, rows, base, devices, project, True)
    verify(identity)
    scores = project_score(project)
    publish(RESULT / "project.json", encoded(scores))
    print("Project", [(k,scores[k]["correct"],scores[k]["macro_f1"]) for k in ("overall","holdout")],
          flush=True)
    passed = False
    if scores["pass"]:
        name = "external1"
        panel = read(REPORT / "external.json")["batches"][name]
        publish(RESULT / "external-slot.json", encoded(dict(name=name,panel=panel)))
        rows = scan(OUT / "panels" / name / "input.jsonl", panel["input"])
        folder = RUN / name
        base = stage(rows, BASE, devices, folder / "baseline")
        seal(folder / "baseline", base, rows)
        predict(identity, rows, base, devices, folder / "candidate")
        verify(identity)
        evaluation = external_score(name, folder / "baseline", folder / "candidate")
        publish(RESULT / "external.json", encoded(evaluation))
        passed = evaluation["transfer"]["pass"]
        print("Transfer", evaluation["transfer"], flush=True)
    publish(RESULT / "outcome.json", encoded({"pass":passed}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", type=int, choices=range(6), nargs="+")
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    if args.dev_only:
        for part in ("dev","public","pilot"):
            print(part, {f:r["overall"]["correct"] for f,r in development(part)["candidates"].items()})
    elif not args.devices or len(args.devices) != len(set(args.devices)):
        parser.error("Distinct device numbers required")
    else:
        run(args.devices)
