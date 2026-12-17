"""Offline diagnostic & ensemble/calibration analyzer over completed research runs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(ROOT / "src"), str(ROOT / "scripts/general_nli"), str(ROOT / "scripts/generalization")]

from ab_factcheck.common import LABELS
import engine as eng
from study import INVALID, lines, read


def load_run_preds_and_probs(panel_name, tag):
    run_dir = eng.RES_OUT / "runs" / panel_name / tag
    recs = eng.index(lines(run_dir / "records.jsonl"))
    routing = read(run_dir / "routing.json")
    preds_raw = eng.predictions_from_records(recs, routing, use_forced=False)
    preds_bf = eng.predictions_from_records(recs, routing, use_forced=True)
    probs = {}
    for item_id, wids in routing.items():
        if len(wids) == 1:
            r = recs[wids[0]]
            lp = r.get("probed_logprobs") or r.get("forced_logprobs") or r.get("label_logprobs")
            probs[item_id] = eng.probs_from_logprobs(lp)
        else:
            probs[item_id] = None
    return recs, routing, preds_raw, preds_bf, probs


def logprob_ensemble(probs_a, probs_b, preds_a, preds_b, w_a=0.5):
    """Symmetric geometric/linear probability ensemble across two readers."""
    out = {}
    for k in preds_a:
        pa, pb = probs_a.get(k), probs_b.get(k)
        if pa and pb:
            scores = {
                lbl: w_a * math.log(max(pa[lbl], 1e-9)) + (1.0 - w_a) * math.log(max(pb[lbl], 1e-9))
                for lbl in LABELS
            }
            out[k] = max(LABELS, key=lambda l: scores[l])
        else:
            out[k] = preds_a[k] if preds_a[k] != INVALID else preds_b[k]
    return out


def linear_prob_ensemble(probs_a, probs_b, preds_a, preds_b, w_a=0.5):
    out = {}
    for k in preds_a:
        pa, pb = probs_a.get(k), probs_b.get(k)
        if pa and pb:
            scores = {lbl: w_a * pa[lbl] + (1.0 - w_a) * pb[lbl] for lbl in LABELS}
            out[k] = max(LABELS, key=lambda l: scores[l])
        else:
            out[k] = preds_a[k] if preds_a[k] != INVALID else preds_b[k]
    return out


def analyze_pair(panel_name, tag_a, tag_b):
    _, gold = eng.load_panel(panel_name)
    _, _, _, pa, pr_a = load_run_preds_and_probs(panel_name, tag_a)
    _, _, _, pb, pr_b = load_run_preds_and_probs(panel_name, tag_b)
    y = {k: g["label"] for k, g in gold.items()}

    disagree = [k for k in y if pa[k] != pb[k]]
    a_right_b_wrong = sum(pa[k] == y[k] and pb[k] != y[k] for k in disagree)
    b_right_a_wrong = sum(pb[k] == y[k] and pa[k] != y[k] for k in disagree)
    both_wrong = sum(pa[k] != y[k] and pb[k] != y[k] for k in disagree)
    oracle = sum(pa[k] == y[k] or pb[k] == y[k] for k in y)

    print(f"\n--- PAIR {panel_name}: {tag_a} vs {tag_b} ---")
    print(
        f"  Disagree: {len(disagree)}/{len(y)} ({len(disagree)/len(y):.1%}) | "
        f"A-only-ok={a_right_b_wrong} B-only-ok={b_right_a_wrong} neither={both_wrong} | "
        f"Oracle={oracle}/{len(y)} ({oracle/len(y):.4f})"
    )
    for w in (0.3, 0.5, 0.7):
        g_ens = logprob_ensemble(pr_a, pr_b, pa, pb, w_a=w)
        l_ens = linear_prob_ensemble(pr_a, pr_b, pa, pb, w_a=w)
        print("  " + eng.format_score_line(f"geo(wA={w})", eng.score_panel(gold, g_ens)))
        print("  " + eng.format_score_line(f"lin(wA={w})", eng.score_panel(gold, l_ens)))


def summarize_all(panels):
    for pname in panels:
        rdir = eng.RES_OUT / "runs" / pname
        if not rdir.exists():
            continue
        _, gold = eng.load_panel(pname)
        print(f"\n================ SUMMARY: {pname} (n={len(gold)}) ================")
        for sub in sorted(rdir.iterdir()):
            if not (sub / "records.jsonl").exists():
                continue
            recs, routing, praw, pbf, probs = load_run_preds_and_probs(pname, sub.name)
            toks = [r["completion_tokens"] for r in recs.values()]
            mt = sum(toks) / max(1, len(toks))
            sraw = eng.score_panel(gold, praw)
            sbf = eng.score_panel(gold, pbf)
            print(eng.format_score_line(sub.name + "[raw]", sraw), f"tok={mt:.0f}")
            if sraw["overall"]["invalid"] > 0:
                print(eng.format_score_line(sub.name + "[bf]", sbf))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panels", nargs="+", default=["pilot", "public", "folio", "anli_r3_dev", "dev", "train_diag"])
    p.add_argument("--pair", nargs=2, default=None)
    a = p.parse_args()
    summarize_all(a.panels)
    if a.pair:
        for pname in a.panels:
            if (eng.RES_OUT / "runs" / pname / a.pair[0] / "records.jsonl").exists() and (
                eng.RES_OUT / "runs" / pname / a.pair[1] / "records.jsonl"
            ).exists():
                analyze_pair(pname, a.pair[0], a.pair[1])
