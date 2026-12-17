"""Analyze Round 4 results (epistemic_v3-med-3072, audit_v2-med-3072, audit-med-2048) and multi-perspective ensembles."""

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(Path(__file__).resolve().parents[1]),
    str(ROOT / "src"),
    str(ROOT / "scripts/general_nli"),
    str(ROOT / "scripts/generalization"),
]

import engine as eng


def load_preds(panel, tag):
    p = eng.RES_OUT / "runs" / panel / tag / "records.jsonl"
    if not p.exists():
        return None, None
    recs = eng.index(eng.lines(p))
    routing = eng.read(eng.RES_OUT / "runs" / panel / tag / "routing.json")
    preds = eng.predictions_from_records(recs, routing, use_forced=True)
    return preds, recs


def vote(models, tie_idx=0):
    keys = list(models[0].keys())
    out = {}
    for k in keys:
        c = Counter(m[k] for m in models).most_common()
        out[k] = c[0][0] if c[0][1] > len(models) / 2 else models[tie_idx][k]
    return out


def main():
    tags = [
        "ordinary-med-2048",
        "epistemic_v2-med-2048",
        "epistemic_v3-med-3072",
        "epistemic_v4-med-3072",
        "audit-med-2048",
        "audit_v2-med-3072",
        "audit_v3-med-3072",
        "epistemic_v2-xhigh-3072",
    ]
    for pn in ("pilot", "public", "anli_r3_dev", "folio"):
        inp, gold = eng.load_panel(pn)
        loaded = {}
        print(f"\n================ {pn} (n={len(gold)}) ================")
        for t in tags:
            pr, recs = load_preds(pn, t)
            if pr is None:
                continue
            loaded[t] = (pr, recs)
            sc = eng.score_panel(gold, pr)
            print("  " + eng.format_score_line(t, sc))

        # Test ensembles
        combos = [
            ("3V(e4,a3,e2x)[t=e4]", ["epistemic_v4-med-3072", "audit_v3-med-3072", "epistemic_v2-xhigh-3072"], 0),
            ("3V(e4,a2,e2x)[t=e4]", ["epistemic_v4-med-3072", "audit_v2-med-3072", "epistemic_v2-xhigh-3072"], 0),
            ("3V(a3,a2,e2x)[t=a3]", ["audit_v3-med-3072", "audit_v2-med-3072", "epistemic_v2-xhigh-3072"], 0),
            ("3V(ep3,aud2,e2x)[t=ep3]", ["epistemic_v3-med-3072", "audit_v2-med-3072", "epistemic_v2-xhigh-3072"], 0),
            ("3V(e2m,e4,a3)[t=e4]", ["epistemic_v2-med-2048", "epistemic_v4-med-3072", "audit_v3-med-3072"], 1),
            ("3V(e4,a3,aud)[t=a3]", ["epistemic_v4-med-3072", "audit_v3-med-3072", "audit-med-2048"], 1),
        ]
        print("  --- Ensembles ---")
        for cname, tlist, ti in combos:
            if not all(t in loaded for t in tlist):
                continue
            v = vote([loaded[t][0] for t in tlist], tie_idx=ti)
            print("  " + eng.format_score_line(cname, eng.score_panel(gold, v)))

        # Pairwise disagreement analysis
        for a, b in [("epistemic_v4-med-3072", "audit_v3-med-3072"), ("epistemic_v4-med-3072", "audit_v2-med-3072"), ("audit_v3-med-3072", "epistemic_v2-xhigh-3072")]:
            if a in loaded and b in loaded:
                pa, pb = loaded[a][0], loaded[b][0]
                dis = [k for k in gold if pa[k] != pb[k]]
                aw = sum(pa[k] == gold[k]["label"] for k in dis)
                bw = sum(pb[k] == gold[k]["label"] for k in dis)
                orc = sum(pa[k] == gold[k]["label"] or pb[k] == gold[k]["label"] for k in gold)
                print(f"  dis({a[:12]} vs {b[:12]})={len(dis)}/{len(gold)} ({len(dis)/len(gold)*100:.1f}%): A_win={aw}, B_win={bw}, both_bad={len(dis)-aw-bw}, oracle={orc}/{len(gold)} ({orc/len(gold)*100:.2f}%)")

        # Show ALL errors of epistemic_v4-med-3072 on pilot!
        if pn == "pilot" and "epistemic_v4-med-3072" in loaded:
            pe4, recs_e4 = loaded["epistemic_v4-med-3072"]
            pa3, _ = loaded["audit_v3-med-3072"]
            pa2, _ = loaded["audit_v2-med-3072"]
            pxh, _ = loaded["epistemic_v2-xhigh-3072"]
            print("\n  --- ALL ERRORS OF epistemic_v4-med-3072 ON PILOT ---")
            for idx, k in enumerate(sorted(k for k in gold if pe4[k] != gold[k]["label"]), 1):
                r = recs_e4[k + "_0"]
                ans = r["text"].split("</think>")[-1].strip().replace("\n", " ")
                print(f"  {idx:2d}. {k} ({gold[k]['source']}) gold={gold[k]['label']:15s} e4={pe4[k]:15s} a3={pa3[k]:15s} a2={pa2[k]:15s} e2x={pxh[k]:15s}")
                print(f"      C: {inp[k]['claim']}")
                print(f"      A: {ans[:220]}")


if __name__ == "__main__":
    main()
