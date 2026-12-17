"""Full Development Validation for BFGV-v2 across dev (639), untouched train_diag (338), and contrast (480).

Strictly uses development panels only (never reads holdout confirm1/confirm2 or external2/external3).
"""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(ROOT / "src"),
    str(ROOT / "scripts/general_nli"),
    str(ROOT / "scripts/generalization"),
]

import bfgv_v2 as b2
import engine as eng
from final_eval import encoded, publish
import phase2_ablations as p2


def score_contrast_invariance(gold, preds):
    """Measure rename=0 vs rename=1 agreement and per-split accuracy on contrast (480)."""
    by_rename = defaultdict(dict)
    for k, g in gold.items():
        by_rename[g["rename"]][k] = g
    acc0 = eng.score_panel(by_rename[0], {k: preds[k] for k in by_rename[0]})["overall"]["accuracy"]
    acc1 = eng.score_panel(by_rename[1], {k: preds[k] for k in by_rename[1]})["overall"]["accuracy"]
    return {"rename0_acc": acc0, "rename1_acc": acc1, "delta_rename": acc1 - acc0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[0, 2, 3, 4, 5])
    p.add_argument("--stage1-mode", default="epistemic_v4")
    p.add_argument("--stage1-tag", default="epistemic_v4-med-3072")
    p.add_argument("--s2-effort", default="xhigh")
    p.add_argument("--s2-budget", type=int, default=2560)
    p.add_argument("--panels", nargs="+", default=["dev", "train_diag", "contrast"])
    a = p.parse_args()
    t0 = time.monotonic()

    spec_s1 = dict(
        budget=3072,
        thinking=True,
        reasoning_effort="medium",
        force_close_think=True,
        probe_logprobs=True,
        batch=24,
        block_size=41,
    )

    summary = {}
    for pn in a.panels:
        print(f"\n================ FULL DEV VALIDATION: {pn} ================", flush=True)
        p2.run_config_on_panel(a.stage1_tag, pn, a.stage1_mode, spec_s1, a.devices)
        preds, res = b2.run_bfgv_v2_on_panel(pn, a.stage1_tag, a.devices, effort=a.s2_effort, budget=a.s2_budget)
        if pn == "contrast":
            _, gold = eng.load_panel(pn)
            inv = score_contrast_invariance(gold, preds)
            res["invariance"] = inv
            print(f"  Contrast invariance: rename0={inv['rename0_acc']:.4f}, rename1={inv['rename1_acc']:.4f}, delta={inv['delta_rename']:+.4f}", flush=True)
        summary[pn] = res

    publish(
        eng.RES_REP / f"full_dev_bfgv_v2-{a.stage1_tag}-{a.s2_effort}-{a.s2_budget}.json",
        encoded(summary),
    )
    print(f"\nFinished Full Dev Validation in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
