"""Phase 3 Round 8: Open-World Closed-World-Assumption Fix (BFGV-v3 & epistemic_v5).

Tests two strictly domain-general upgrades across ALL 5 core dev panels
(pw_owa_dev [340], anli_r3_dev [301], pilot [183], public [192], folio [204]):
  Option A: Stage 1 = epistemic_v4-med-3072 (cached!) + Stage 2 = BFGV-v3 (adds CWA to F5)
  Option B: Stage 1 = epistemic_v5-med-3072 (adds explicit open-world rule) + Stage 2 = BFGV-v3
"""

import argparse
from collections import Counter
import math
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

from ab_factcheck.common import LABELS
import bfgv_v2 as b2
import engine as eng
from final_eval import encoded, publish
import phase2_ablations as p2
import phase3_methods as p3
import prompts as pr
from study import lines, read


def run_bfgv_v3_on_panel(panel_name, stage1_tag, devices, *, effort="xhigh", budget=2560):
    rows, gold = eng.load_panel(panel_name)
    s1_dir = eng.RES_OUT / "runs" / panel_name / stage1_tag
    s1_recs = eng.index(lines(s1_dir / "records.jsonl"))
    s1_rout = read(s1_dir / "routing.json")
    s1_preds = eng.predictions_from_records(s1_recs, s1_rout, use_forced=True)
    s1_args = {
        k: p3.extract_argument(s1_recs[s1_rout[k][0]], max_chars=500) if s1_rout[k] else ""
        for k in rows
    }

    sr_ids = sorted(k for k in rows if s1_preds[k] in ("SUPPORTS", "REFUTES"))
    sub_rows = [rows[k] for k in sr_ids]
    ce_to_k = {(rows[k]["claim"], rows[k]["evidence"]): k for k in sr_ids}

    def build_v3(c, e):
        k = ce_to_k.get((c, e))
        if k is None:
            for ck in sr_ids:
                if rows[ck]["claim"] == c:
                    k = ck
                    break
        return pr.build_bfgv_v3_messages(c, e, s1_preds[k], s1_args[k])

    spec = dict(
        budget=budget,
        thinking=True,
        reasoning_effort=effort,
        force_close_think=False,
        probe_logprobs=False,
        batch=24,
    )
    out_dir = eng.RES_OUT / "runs" / panel_name / f"bfgv_v3-{effort}-{budget}-{stage1_tag}"
    bs = min(41, max(1, math.ceil(len(sub_rows) / len(devices))))
    recs_2, rout_2 = eng.run_chat_job(sub_rows, build_v3, spec, devices, out_dir, block_size=bs)

    final_gated = s1_preds.copy()
    code_counts = Counter()
    code_hits = Counter()
    code_misses = Counter()

    for k in sr_ids:
        wids = rout_2.get(k, [])
        if len(wids) != 1:
            continue
        rec = recs_2[wids[0]]
        lbl_g, code, changed = b2.parse_bfgv_v2_record(rec, s1_preds[k])
        final_gated[k] = lbl_g
        code_counts[code] += 1
        if changed:
            if lbl_g == gold[k]["label"]:
                code_hits[code] += 1
            elif s1_preds[k] == gold[k]["label"]:
                code_misses[code] += 1

    tok_s1 = sum(r.get("completion_tokens", 0) for r in s1_recs.values()) / max(1, len(rows))
    tok_s2 = sum(r.get("completion_tokens", 0) for r in recs_2.values()) / max(1, len(rows))
    y = {k: g["label"] for k, g in gold.items()}
    fixed = sum(final_gated[k] == y[k] and s1_preds[k] != y[k] for k in y)
    broken = sum(s1_preds[k] == y[k] and final_gated[k] != y[k] for k in y)
    changed_tot = sum(final_gated[k] != s1_preds[k] for k in y)

    sc_s1 = eng.score_panel(gold, s1_preds)
    sc_g = eng.score_panel(gold, final_gated)
    print(f"\n=== BFGV-v3 Summary: {panel_name} (stage1={stage1_tag}, s2={effort}/{budget}, audited={len(sr_ids)}/{len(rows)}) ===", flush=True)
    print("  " + eng.format_score_line("Stage1", sc_s1), f"tok={tok_s1:.0f}", flush=True)
    print("  " + eng.format_score_line("S2-v3_gated", sc_g), f"changed={changed_tot} (+{fixed}/-{broken}) tok={tok_s1+tok_s2:.0f}", flush=True)
    print(f"  Codes: {dict(code_counts)} | Hits: {dict(code_hits)} | Misses: {dict(code_misses)}", flush=True)

    res = {
        "stage1": sc_s1,
        "s2_gated": sc_g,
        "codes": dict(code_counts),
        "hits": dict(code_hits),
        "misses": dict(code_misses),
        "mean_tokens": {"stage1": tok_s1, "stage2": tok_s2, "total": tok_s1 + tok_s2},
    }
    publish(eng.RES_REP / "runs" / panel_name / f"bfgv_v3-{effort}-{budget}-{stage1_tag}.json", encoded(res))
    return final_gated, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--panels", nargs="+", default=["pw_owa_dev", "anli_r3_dev", "pilot", "public", "folio"])
    a = p.parse_args()
    t0 = time.monotonic()

    print("\n================ ROUND 8A: Option A (epistemic_v4-med-3072 + BFGV-v3) ================", flush=True)
    for pn in a.panels:
        run_bfgv_v3_on_panel(pn, "epistemic_v4-med-3072", a.devices, effort="xhigh", budget=2560)

    print("\n================ ROUND 8B: Option B (epistemic_v5-med-3072 + BFGV-v3) ================", flush=True)
    spec_s1 = dict(
        budget=3072, thinking=True, reasoning_effort="medium",
        force_close_think=True, probe_logprobs=True, batch=24, block_size=29,
    )
    for pn in a.panels:
        p2.run_config_on_panel("epistemic_v5-med-3072", pn, "epistemic_v5", spec_s1, a.devices)
        run_bfgv_v3_on_panel(pn, "epistemic_v5-med-3072", a.devices, effort="xhigh", budget=2560)

    print(f"\nFinished Round 8 in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
