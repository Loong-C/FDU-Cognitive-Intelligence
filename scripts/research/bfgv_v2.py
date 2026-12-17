"""BFGV-v2: Structured Closed-Taxonomy Fallacy-Gated Verification (F1-F5 + POLARITY, stop-only).

Design principles (100% domain-general, single-item isolated, zero model weight changes):
1. Stage 1: Balanced medium-effort NLI reader (epistemic_v4-med-3072, budget-forced -> 0 INVALIDs).
2. Stage 2 (on Stage 1 in {SUPPORTS, REFUTES}): Closed-taxonomy structural fallacy auditor
   checking ONLY five formal evidential fallacies (F1-F5) plus direct POLARITY reversal,
   under a principled burden-of-proof completion rule:
   - Unfinished / budget-truncated audit traces (finish_reason != 'stop') RETAIN Stage 1.
   - Completed audits returning FALLACY: NONE RETAIN Stage 1.
   - Completed audits citing FALLACY: F1..F5 with FINAL: NOT ENOUGH INFO overturn to NEI.
   - Completed audits citing FALLACY: POLARITY with opposite SUP/REF label flip polarity.
"""

import argparse
from collections import Counter
import math
from pathlib import Path
import re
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
from study import INVALID, lines, read

VALID_FALLACIES = {"NONE", "F1", "F2", "F3", "F4", "F5", "POLARITY"}


def parse_bfgv_v2_record(record, stage1_label):
    """Apply burden-of-proof stop-only + closed-taxonomy F1-F5/POLARITY gate.

    Returns (final_label, fallacy_code, applied_change_bool).
    """
    if record.get("finish_reason") != "stop":
        return stage1_label, "TRUNCATED", False
    txt = record.get("text", "")
    after = txt.split("</think>", 1)[1] if "</think>" in txt else txt
    m_code = re.search(r"(?im)^\s*[*`]*FALLACY\s*:\s*[*`]*([A-Z0-9_]+)", after)
    code = m_code.group(1).upper() if m_code else "MISSING"
    if code not in VALID_FALLACIES:
        code = "INVALID_CODE"
    pred = eng.extract_label(record, use_forced=False)
    if pred not in LABELS:
        return stage1_label, code, False
    if code == "NONE":
        return stage1_label, "NONE", False
    if code in ("F1", "F2", "F3", "F4", "F5"):
        if pred == "NOT ENOUGH INFO":
            return "NOT ENOUGH INFO", code, (stage1_label != "NOT ENOUGH INFO")
        return stage1_label, code, False
    if code == "POLARITY":
        if pred in ("SUPPORTS", "REFUTES") and pred != stage1_label:
            return pred, "POLARITY", True
        return stage1_label, "POLARITY", False
    return stage1_label, code, False


def run_bfgv_v2_on_panel(panel_name, stage1_tag, devices, *, effort="xhigh", budget=2560):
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

    def build_v2(c, e):
        k = ce_to_k.get((c, e))
        if k is None:
            for ck in sr_ids:
                if rows[ck]["claim"] == c:
                    k = ck
                    break
        return pr.build_bfgv_v2_messages(c, e, s1_preds[k], s1_args[k])

    spec = dict(
        budget=budget,
        thinking=True,
        reasoning_effort=effort,
        force_close_think=False,
        probe_logprobs=False,
        batch=24,
    )
    out_dir = eng.RES_OUT / "runs" / panel_name / f"bfgv_v2-{effort}-{budget}-{stage1_tag}"
    bs = min(41, max(1, math.ceil(len(sub_rows) / len(devices))))
    recs_2, rout_2 = eng.run_chat_job(sub_rows, build_v2, spec, devices, out_dir, block_size=bs)

    final_gated = s1_preds.copy()
    final_raw_stop = s1_preds.copy()
    code_counts = Counter()
    code_hits = Counter()
    code_misses = Counter()

    for k in sr_ids:
        wids = rout_2.get(k, [])
        if len(wids) != 1:
            continue
        rec = recs_2[wids[0]]
        lbl_g, code, changed = parse_bfgv_v2_record(rec, s1_preds[k])
        final_gated[k] = lbl_g
        code_counts[code] += 1
        if changed:
            if lbl_g == gold[k]["label"]:
                code_hits[code] += 1
            elif s1_preds[k] == gold[k]["label"]:
                code_misses[code] += 1
        lbl_raw = eng.extract_label(rec, use_forced=False)
        if lbl_raw in LABELS:
            final_raw_stop[k] = lbl_raw

    tok_s1 = sum(r.get("completion_tokens", 0) for r in s1_recs.values()) / max(1, len(rows))
    tok_s2 = sum(r.get("completion_tokens", 0) for r in recs_2.values()) / max(1, len(rows))

    def flip_str(base_p, new_p):
        y = {k: g["label"] for k, g in gold.items()}
        fixed = sum(new_p[k] == y[k] and base_p[k] != y[k] for k in y)
        broken = sum(base_p[k] == y[k] and new_p[k] != y[k] for k in y)
        changed = sum(new_p[k] != base_p[k] for k in y)
        return f"changed={changed} (+{fixed}/-{broken})"

    sc_s1 = eng.score_panel(gold, s1_preds)
    sc_raw = eng.score_panel(gold, final_raw_stop)
    sc_gated = eng.score_panel(gold, final_gated)

    print(f"\n=== BFGV-v2 Summary: {panel_name} (stage1={stage1_tag}, s2={effort}/{budget}, audited={len(sr_ids)}/{len(rows)}) ===", flush=True)
    print("  " + eng.format_score_line("Stage1", sc_s1), f"tok={tok_s1:.0f}", flush=True)
    print("  " + eng.format_score_line("S2-stop_raw", sc_raw), flip_str(s1_preds, final_raw_stop), f"tok={tok_s1+tok_s2:.0f}", flush=True)
    print("  " + eng.format_score_line("S2-F1F5_gated", sc_gated), flip_str(s1_preds, final_gated), f"tok={tok_s1+tok_s2:.0f}", flush=True)
    print(f"  Codes: {dict(code_counts)} | Hits: {dict(code_hits)} | Misses: {dict(code_misses)}", flush=True)

    res = {
        "stage1": sc_s1,
        "s2_stop_raw": sc_raw,
        "s2_gated": sc_gated,
        "codes": dict(code_counts),
        "hits": dict(code_hits),
        "misses": dict(code_misses),
        "mean_tokens": {"stage1": tok_s1, "stage2": tok_s2, "total": tok_s1 + tok_s2},
    }
    publish(eng.RES_REP / "runs" / panel_name / f"bfgv_v2-{effort}-{budget}-{stage1_tag}.json", encoded(res))
    return final_gated, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[0, 2, 3, 4, 5])
    p.add_argument("--stage1", default="epistemic_v4-med-3072")
    p.add_argument("--panels", nargs="+", default=["pilot", "public", "anli_r3_dev", "folio"])
    p.add_argument("--effort", default="xhigh")
    p.add_argument("--budget", type=int, default=2560)
    a = p.parse_args()
    t0 = time.monotonic()

    print(f"\n================ PHASE 3 ROUND 7: BFGV-v2 ({a.effort}, budget={a.budget}) ================", flush=True)
    for pn in a.panels:
        run_bfgv_v2_on_panel(pn, a.stage1, a.devices, effort=a.effort, budget=a.budget)

    print(f"\nFinished BFGV-v2 Round 7 in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
