"""Bidirectional Fallacy-Gated Verification (BFGV).

Stage 1: Balanced medium-effort NLI reader (e.g., epistemic_v4-med-3072) producing
         initial verdict V1 and concise explanation R1.
Stage 2A (on V1 in {SUPPORTS, REFUTES}): Fallacy-Specific Soundness Audit checking
         whether R1 commits any of 6 formal evidential fallacies, with a strict
         ordinary-language CONFIRM guardrail.
Stage 2B (on V1 == NOT ENOUGH INFO): Missing-Link Evidence Recovery Audit scanning
         every sentence of the premise for overlooked indirect clues or pedantic false-NEI.

Strictly single-item isolated, bidirectional (SUPPORTS/REFUTES <-> NOT ENOUGH INFO),
and supports exact ablation of Stage 1 vs +2A vs +2B vs Full BFGV.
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
import engine as eng
from final_eval import encoded, publish
import phase3_methods as p3
import prompts as pr
from study import lines, read


def run_bfgv_on_panel(
    panel_name,
    stage1_tag,
    devices,
    *,
    effort_2a="medium",
    effort_2b="medium",
    budget=3072,
    run_2a=True,
    run_2b=True,
):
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
    nei_ids = sorted(k for k in rows if s1_preds[k] == "NOT ENOUGH INFO")

    p_2a = s1_preds.copy()
    p_2b = s1_preds.copy()
    p_full = s1_preds.copy()
    tok_s1 = sum(r.get("completion_tokens", 0) for r in s1_recs.values()) / max(1, len(rows))
    tok_2a = 0.0
    tok_2b = 0.0

    if run_2a and sr_ids:
        sub_rows = [rows[k] for k in sr_ids]
        ce_to_k = {(rows[k]["claim"], rows[k]["evidence"]): k for k in sr_ids}

        def build_2a(c, e):
            k = ce_to_k.get((c, e))
            if k is None:
                for ck in sr_ids:
                    if rows[ck]["claim"] == c:
                        k = ck
                        break
            return pr.build_bfgv_soundness_messages(c, e, s1_preds[k], s1_args[k])

        spec_2a = dict(
            budget=budget,
            thinking=True,
            reasoning_effort=effort_2a,
            force_close_think=True,
            probe_logprobs=True,
            batch=24,
        )
        out_2a = eng.RES_OUT / "runs" / panel_name / f"bfgv2a-{effort_2a}-{stage1_tag}"
        bs = min(41, max(1, math.ceil(len(sub_rows) / len(devices))))
        recs_2a, rout_2a = eng.run_chat_job(sub_rows, build_2a, spec_2a, devices, out_2a, block_size=bs)
        preds_2a = eng.predictions_from_records(recs_2a, rout_2a, use_forced=True)
        tok_2a = sum(r.get("completion_tokens", 0) for r in recs_2a.values()) / max(1, len(rows))
        for k in sr_ids:
            if preds_2a[k] in LABELS:
                p_2a[k] = preds_2a[k]
                p_full[k] = preds_2a[k]

    if run_2b and nei_ids:
        sub_rows = [rows[k] for k in nei_ids]
        ce_to_k = {(rows[k]["claim"], rows[k]["evidence"]): k for k in nei_ids}

        def build_2b(c, e):
            k = ce_to_k.get((c, e))
            if k is None:
                for ck in nei_ids:
                    if rows[ck]["claim"] == c:
                        k = ck
                        break
            return pr.build_bfgv_recovery_messages(c, e, s1_args[k])

        spec_2b = dict(
            budget=budget,
            thinking=True,
            reasoning_effort=effort_2b,
            force_close_think=True,
            probe_logprobs=True,
            batch=24,
        )
        out_2b = eng.RES_OUT / "runs" / panel_name / f"bfgv2b-{effort_2b}-{stage1_tag}"
        bs = min(41, max(1, math.ceil(len(sub_rows) / len(devices))))
        recs_2b, rout_2b = eng.run_chat_job(sub_rows, build_2b, spec_2b, devices, out_2b, block_size=bs)
        preds_2b = eng.predictions_from_records(recs_2b, rout_2b, use_forced=True)
        tok_2b = sum(r.get("completion_tokens", 0) for r in recs_2b.values()) / max(1, len(rows))
        for k in nei_ids:
            if preds_2b[k] in LABELS:
                p_2b[k] = preds_2b[k]
                p_full[k] = preds_2b[k]

    def flip_stats(base_p, new_p):
        y = {k: g["label"] for k, g in gold.items()}
        fixed = sum(new_p[k] == y[k] and base_p[k] != y[k] for k in y)
        broken = sum(base_p[k] == y[k] and new_p[k] != y[k] for k in y)
        changed = sum(new_p[k] != base_p[k] for k in y)
        return f"changed={changed} (+{fixed}/-{broken})"

    print(f"\n=== BFGV Summary: {panel_name} (stage1={stage1_tag}, 2a={effort_2a}[{len(sr_ids)}], 2b={effort_2b}[{len(nei_ids)}]) ===", flush=True)
    sc_s1 = eng.score_panel(gold, s1_preds)
    print("  " + eng.format_score_line("Stage1", sc_s1), f"tok={tok_s1:.0f}", flush=True)
    res = {"stage1": sc_s1}
    if run_2a:
        sc_2a = eng.score_panel(gold, p_2a)
        res["plus_2a"] = sc_2a
        print("  " + eng.format_score_line(f"+2A({effort_2a})", sc_2a), flip_stats(s1_preds, p_2a), f"tok={tok_s1+tok_2a:.0f}", flush=True)
    if run_2b:
        sc_2b = eng.score_panel(gold, p_2b)
        res["plus_2b"] = sc_2b
        print("  " + eng.format_score_line(f"+2B({effort_2b})", sc_2b), flip_stats(s1_preds, p_2b), f"tok={tok_s1+tok_2b:.0f}", flush=True)
    if run_2a and run_2b:
        sc_full = eng.score_panel(gold, p_full)
        res["full_bfgv"] = sc_full
        print("  " + eng.format_score_line(f"FULL({effort_2a}/{effort_2b})", sc_full), flip_stats(s1_preds, p_full), f"tok={tok_s1+tok_2a+tok_2b:.0f}", flush=True)
    tag_rep = f"bfgv-{effort_2a}-{effort_2b}-{stage1_tag}.json"
    publish(eng.RES_REP / "runs" / panel_name / tag_rep, encoded(res))
    return p_full, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[0, 2, 3, 4, 5])
    p.add_argument("--stage1", default="epistemic_v4-med-3072")
    p.add_argument("--panels", nargs="+", default=["pilot", "public", "anli_r3_dev", "folio"])
    p.add_argument("--effort-2a", default="medium")
    p.add_argument("--effort-2b", default="medium")
    p.add_argument("--also-xhigh-2a", action="store_true")
    a = p.parse_args()
    t0 = time.monotonic()

    print("\n================ PHASE 3 ROUND 6: BFGV (medium/medium) ================", flush=True)
    for pn in a.panels:
        run_bfgv_on_panel(pn, a.stage1, a.devices, effort_2a=a.effort_2a, effort_2b=a.effort_2b)

    if a.also_xhigh_2a:
        print("\n================ PHASE 3 ROUND 6B: BFGV 2A-xhigh ablation on pilot + anli_r3_dev ================", flush=True)
        for pn in ("pilot", "anli_r3_dev"):
            run_bfgv_on_panel(pn, a.stage1, a.devices, effort_2a="xhigh", effort_2b=a.effort_2b, run_2a=True, run_2b=True)

    print(f"\nFinished BFGV Round 6 in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
