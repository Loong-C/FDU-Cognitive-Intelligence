"""Diagnostic inspection of stop-only BFGV-2A-xhigh on pilot and anli_r3_dev."""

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


def main():
    for pn in ("pilot", "anli_r3_dev"):
        inp, gold = eng.load_panel(pn)
        p1 = eng.predictions_from_records(
            eng.index(eng.lines(eng.RES_OUT / f"runs/{pn}/epistemic_v4-med-3072/records.jsonl")),
            eng.read(eng.RES_OUT / f"runs/{pn}/epistemic_v4-med-3072/routing.json"),
            use_forced=True,
        )
        r2a = eng.index(eng.lines(eng.RES_OUT / f"runs/{pn}/bfgv2a-xhigh-epistemic_v4-med-3072/records.jsonl"))
        rt2a = eng.read(eng.RES_OUT / f"runs/{pn}/bfgv2a-xhigh-epistemic_v4-med-3072/routing.json")
        p2a_clean = eng.predictions_from_records(r2a, rt2a, use_forced=False)
        comb = {k: (p2a_clean[k] if k in p2a_clean and p2a_clean[k] != "INVALID" else p1[k]) for k in gold}
        print(f"\n================ {pn} ================")
        print("--- BROKEN BY 2A-xh(stop_only) ---")
        for k in sorted(gold):
            if p1[k] == gold[k]["label"] and comb[k] != gold[k]["label"]:
                rec = r2a[rt2a[k][0]]
                ans = rec["text"].split("</think>")[-1].strip().replace("\n", " ")
                print(f"  {k} ({gold[k].get('source','')}) gold={gold[k]['label']} -> {comb[k]} tok={rec['completion_tokens']}")
                print(f"    C: {inp[k]['claim'][:115]}")
                print(f"    A: {ans[:230]}")
        if pn == "pilot":
            print("--- FIXED BY 2A-xh(stop_only) ---")
            for k in sorted(gold):
                if comb[k] == gold[k]["label"] and p1[k] != gold[k]["label"]:
                    rec = r2a[rt2a[k][0]]
                    ans = rec["text"].split("</think>")[-1].strip().replace("\n", " ")
                    print(f"  {k} ({gold[k].get('source','')}) {p1[k]} -> {comb[k]} tok={rec['completion_tokens']}")
                    print(f"    A: {ans[:210]}")
            print("--- ALL REMAINING ERRORS ON PILOT ---")
            for k in sorted(gold):
                if comb[k] != gold[k]["label"]:
                    print(f"  {k} ({gold[k].get('source','')}) gold={gold[k]['label']:15s} s1={p1[k]:15s} fin={comb[k]:15s} | C: {inp[k]['claim'][:95]}")


if __name__ == "__main__":
    main()
