"""Diagnose baseline ordinary-xhigh vs BFGV-v2 on strictly disjoint pw_owa_dev (340)."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(Path(__file__).resolve().parents[1]),
    str(ROOT / "src"),
    str(ROOT / "scripts/general_nli"),
    str(ROOT / "scripts/generalization"),
]

import bfgv_v2 as b2
import engine as eng
import phase2_ablations as p2
from study import lines, read


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    a = p.parse_args()
    t0 = time.monotonic()

    spec_base = dict(
        budget=3072, thinking=True, reasoning_effort="xhigh",
        force_close_think=False, probe_logprobs=False, batch=24, block_size=29,
    )
    spec_s1 = dict(
        budget=3072, thinking=True, reasoning_effort="medium",
        force_close_think=True, probe_logprobs=True, batch=24, block_size=29,
    )

    print("\n================ PW_OWA_DEV: Baseline ordinary-xhigh-3072 ================", flush=True)
    p2.run_config_on_panel("ordinary-xhigh-3072", "pw_owa_dev", "ordinary", spec_base, a.devices)

    print("\n================ PW_OWA_DEV: BFGV-v2 (Stage 1 + Stage 2) ================", flush=True)
    p2.run_config_on_panel("epistemic_v4-med-3072", "pw_owa_dev", "epistemic_v4", spec_s1, a.devices)
    preds, res = b2.run_bfgv_v2_on_panel("pw_owa_dev", "epistemic_v4-med-3072", a.devices, effort="xhigh", budget=2560)

    # Print exact error examples of BFGV-v2 on pw_owa_dev (designated disjoint dev panel)
    inp, gold = eng.load_panel("pw_owa_dev")
    s1_recs = eng.index(lines(eng.RES_OUT / "runs/pw_owa_dev/epistemic_v4-med-3072/records.jsonl"))
    s1_rout = read(eng.RES_OUT / "runs/pw_owa_dev/epistemic_v4-med-3072/routing.json")
    s2_recs = eng.index(lines(eng.RES_OUT / "runs/pw_owa_dev/bfgv_v2-xhigh-2560-epistemic_v4-med-3072/records.jsonl"))
    s2_rout = read(eng.RES_OUT / "runs/pw_owa_dev/bfgv_v2-xhigh-2560-epistemic_v4-med-3072/routing.json")

    errs = [k for k in sorted(gold) if preds[k] != gold[k]["label"]]
    cm = Counter((gold[k]["label"][:3], preds[k][:3]) for k in gold)
    print(f"\n=== pw_owa_dev BFGV-v2 Confusion Matrix: {dict(sorted(cm.items()))} (total errs={len(errs)}) ===")
    for idx, k in enumerate(errs, 1):
        r1 = s1_recs[s1_rout[k][0]]
        a1 = r1["text"].split("</think>")[-1].strip().replace("\n", " ")
        a2 = ""
        if k in s2_rout and s2_rout[k]:
            r2 = s2_recs[s2_rout[k][0]]
            a2 = r2["text"].split("</think>")[-1].strip().replace("\n", " ")
        print(f"\n  {idx:2d}. {k} gold={gold[k]['label']} pred={preds[k]} tok1={r1['completion_tokens']}")
        print(f"      C: {inp[k]['claim']}")
        print(f"      E: {inp[k]['evidence'][:420]}")
        print(f"      S1: {a1[:240]}")
        if a2:
            print(f"      S2: {a2[:240]}")

    print(f"\nFinished pw_owa_dev diagnostic in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
