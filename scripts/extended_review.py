"""Attempt 003. Extra reasoning only after an unresolved model call."""
import argparse
from pathlib import Path

import adaptive_review as a
from assess import answers, seal, external_score, project_score, public_baseline
from policy import BASE, REVIEW, FALLBACK, NEUTRAL, AUX, VERIFIER, apply, route
from study import (OLD, OUT, REPORT, ROOT, INVALID, encoded, gate, index, lines,
                   metrics, publish, read, subset)

SELF = Path(__file__).resolve()
RUN = OUT / "attempt-003"
RESULT = REPORT / "attempt-003"
EXTRA = dict(REVIEW, budget=3072)
PANELS = ("dev", "public", "pilot")
RULES = ("recover", "scaled", "full", "scaled+recover", "full+recover")


def requests(base, details, rule):
    if rule not in RULES:
        raise ValueError("Unknown rule")
    invalid, checks = route(base, "both")
    ids = invalid if "recover" in rule else set()
    if rule != "recover":
        ids.update(k for k in checks if details[k] == (INVALID, REVIEW["budget"]))
    return ids


def decide(base, old, details, sizes, extra, rule):
    pred = old.copy()
    for k in requests(base, details, rule):
        label, count = extra[k]
        if base[k] == INVALID:
            if label != INVALID:
                pred[k] = label
        elif label == NEUTRAL:
            cap = EXTRA["budget"]
            if rule.startswith("scaled"):
                cap = min(cap, REVIEW["budget"] + 4 * sizes[k])
            if count <= cap:
                pred[k] = NEUTRAL
    return pred


def supplement(inputs, devices, folder):
    from validate import stage
    print(folder.parent.name, folder.name, "supplementary items", len(inputs), flush=True)
    labels = stage(inputs, EXTRA, devices, folder)
    details = a.verified_details(folder.glob("block-*"))
    a.check_labels(details, labels)
    return details


def second(base, recovery, details, sizes):
    checks = route(base, "both")[1]
    limited = a.checked_review({k: details[k] for k in checks}, sizes, 4)
    return apply(base, recovery, limited, "both")


def panel(name):
    from validate import scan
    if name not in PANELS:
        raise ValueError("Development only")
    path = OUT / "panels" / name
    folder = OUT / "runs" / name
    manifest = read(path / "manifest.json")
    rows = scan(path / "input.jsonl", manifest["input"])
    if a.sha((path / "gold.jsonl").read_bytes()) != manifest["gold"]:
        raise ValueError("Development keys changed")
    base = public_baseline() if name == "public" else {
        r["id"]: r["predicted_label"] for r in lines(OLD / "predictions.jsonl")
        if r["id"] in rows}
    tag = a.PILOT if name == "pilot" else VERIFIER
    details = a.verified_details([folder / tag / "primary"])
    if name != "pilot":
        a.check_labels(details, answers(folder / tag))
    if rows.keys() != base.keys() or details.keys() != rows.keys():
        raise ValueError("Incomplete panel")
    sizes = a.lengths(rows)
    old = second(base, answers(folder / AUX), details, sizes)
    return rows, base, old, details, sizes


def summarize(name, data, extra):
    rows, base, old, details, sizes = data
    meta = index(lines(OUT / "panels" / name / "gold.jsonl"))
    y = {k: x["label"] for k, x in meta.items()}

    def score(p, calls):
        m = dict(overall=metrics(y, p), calls=calls,
                 corrected=sum(old[k] != y[k] == p[k] for k in rows),
                 lost=sum(old[k] == y[k] != p[k] for k in rows))
        if name == "public":
            for source in ("anli", "control", "wanli"):
                m[source] = subset(y, p, [k for k in meta if meta[k]["source"] == source])
        return m

    result = dict(baseline=score(base, 0), prior=score(old, 0))
    previous = read(REPORT / "dev" / name / "adaptive.json")["candidates"]["4"]["overall"]
    if result["prior"]["overall"] != previous:
        raise ValueError("Second attempt development mismatch")
    for rule in RULES:
        pred = decide(base, old, details, sizes, extra, rule)
        result[rule] = score(pred, len(requests(base, details, rule)))
    publish(RESULT / (name + ".json"), encoded(result))
    print(name, {r: result[r]["overall"]["correct"] for r in result}, flush=True)
    return result


def select(dev, public):
    def average(rule):
        return sum(public[rule][src]["macro_f1"] for src in ("anli", "control", "wanli")) / 3
    scores = {}
    for rule in RULES:
        m = dev[rule]["overall"]
        if (gate(m) and m["correct"] > dev["prior"]["overall"]["correct"]
                and average(rule) >= average("baseline") - .02):
            scores[rule] = (m["accuracy"] + m["macro_f1"] + average(rule)) / 3
    if not scores:
        return None
    return min((r for r in scores if scores[r] >= max(scores.values()) - .005),
               key=lambda r: (dev[r]["calls"] + public[r]["calls"], -scores[r], RULES.index(r)))


def development(devices):
    panels = {name: panel(name) for name in PANELS}
    pending = {}
    for rows, base, old, details, sizes in panels.values():
        ids = requests(base, details, "full+recover")
        if ids & pending.keys():
            raise ValueError("Overlapping development panels")
        pending.update({k: rows[k] for k in ids})
    extra = supplement(pending, devices, RUN / "development")
    reports = {name: summarize(name, data, extra) for name, data in panels.items()}
    selected = select(reports["dev"], reports["public"])
    print("Selected", selected, flush=True)
    return selected, extra


def verify_previous():
    from validate import verify
    for result in (a.PREVIOUS, a.RESULT):
        verify(read(result / "freeze.json"))
        if read(result / "outcome.json")["pass"] or (result / "external-slot.json").exists():
            raise ValueError("Unexpected previous outcome")
    prev = read(a.RESULT / "freeze.json")
    if prev["factor"] != 4 or prev["rule"] != "both":
        raise ValueError("Wrong prior procedure")
    return prev


def register():
    from validate import code_hashes
    prev = verify_previous()
    files = [SELF, a.SELF, RESULT / "protocol.md", a.RESULT / "freeze.json",
             a.RESULT / "outcome.json", a.RESULT / "project.json", a.RUN / "project/seal.json"]
    for name in PANELS:
        files.append(OUT / "panels" / name / "manifest.json")
        files.append(OUT / "runs" / name / AUX / "seal.json")
    for pattern in ("block-*/receipts/*.json", "block-*/seal.json"):
        files.extend((a.RUN / "project/review").glob(pattern))
    identity = dict(attempt=3, code=code_hashes(), model=prev["model"],
                    baseline=prev["baseline"], primary=BASE, recovery=FALLBACK,
                    review=REVIEW, extra=EXTRA, evidence=a.paths_digest(files))
    publish(RESULT / "registration.json", encoded(identity))
    return identity


def freeze(identity, rule):
    from validate import verify
    verify_previous()
    verify(identity)
    files = [RESULT / (name + ".json") for name in PANELS]
    files.extend([RESULT / "registration.json", RUN / "development/inputs.json"])
    for pattern in ("block-*/receipts/*.json", "block-*/seal.json"):
        files.extend((RUN / "development").glob(pattern))
    frozen = dict(identity, rule=rule, evidence={**identity["evidence"], **a.paths_digest(files)})
    publish(RESULT / "freeze.json", encoded(frozen))
    return frozen


def predict(frozen, rows, base, devices, dest, cached=None):
    from validate import stage, verify
    if rows.keys() != base.keys():
        raise ValueError("Incomplete baseline")
    recover, checks = route(base, "both")
    if cached is not None:
        recovery, details = a.previous(rows, base)
        folder = a.RUN / "project/review"
        new = a.verified_details(folder.glob("block-*"))
        a.check_labels(new, a.blocks(folder))
        if details.keys() & new.keys():
            raise ValueError("Overlapping review records")
        details.update(new)
    else:
        recovery = stage({k: rows[k] for k in recover}, FALLBACK, devices, dest / "recovery")
        folder = dest / "review"
        labels = stage({k: rows[k] for k in checks}, REVIEW, devices, folder)
        details = a.verified_details(folder.glob("block-*"))
        a.check_labels(details, labels)
    sizes = a.lengths(rows)
    old = second(base, recovery, details, sizes)
    rule = frozen["rule"]
    ids = requests(base, details, rule)
    extra = {}
    if cached is not None:
        if old != answers(a.RUN / "project"):
            raise ValueError("Could not reproduce second attempt")
        for name in ("dev", "pilot"):
            inputs = index(lines(OUT / "panels" / name / "input.jsonl"))
            for k in ids & inputs.keys():
                if inputs[k] != rows[k]:
                    raise ValueError("Mismatched cache input")
                extra[k] = cached[k]
    todo = {k: rows[k] for k in ids if k not in extra}
    extra.update(supplement(todo, devices, dest / "supplement"))
    verify(frozen)
    seal(dest, decide(base, old, details, sizes, extra, rule), rows)


def run(devices):
    from validate import scan, stage, verify
    if (RESULT / "outcome.json").exists():
        print("Already evaluated", read(RESULT / "outcome.json"))
        return
    identity = register()
    rule, cached = development(devices)
    if rule is None:
        publish(RESULT / "outcome.json", encoded({"stage": "development", "pass": False}))
        return
    frozen = freeze(identity, rule)
    project = RUN / "project"
    if not (project / "seal.json").exists():
        rows = scan(ROOT / "outputs/general_nli/final/input.jsonl",
                    read(OLD / "blind_input.json")["sha256"])
        if len(rows) != 4407:
            raise ValueError("Unexpected project size")
        base = {k: r["predicted_label"] for k, r in index(lines(OLD / "predictions.jsonl")).items()}
        predict(frozen, rows, base, devices, project, cached)
    verify(frozen)
    scores = project_score(project)
    publish(RESULT / "project.json", encoded(scores))
    print("Project", [(k, scores[k]["correct"], scores[k]["macro_f1"])
                      for k in ("overall", "holdout")], flush=True)
    passed = False
    if scores["pass"]:
        name = "external1"
        manifest = read(REPORT / "external.json")["batches"][name]
        publish(RESULT / "external-slot.json", encoded(dict(name=name, panel=manifest)))
        rows = scan(OUT / "panels" / name / "input.jsonl", manifest["input"])
        folder = RUN / name
        base = stage(rows, BASE, devices, folder / "baseline")
        seal(folder / "baseline", base, rows)
        predict(frozen, rows, base, devices, folder / "candidate")
        verify(frozen)
        evaluation = external_score(name, folder / "baseline", folder / "candidate")
        publish(RESULT / "external.json", encoded(evaluation))
        passed = evaluation["transfer"]["pass"]
        print("Transfer", evaluation["transfer"], flush=True)
    publish(RESULT / "outcome.json", encoded({"pass": passed}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", type=int, choices=range(6), nargs="+", required=True)
    args = parser.parse_args()
    if len(set(args.devices)) != len(args.devices):
        parser.error("Distinct device numbers required")
    run(args.devices)
