"""Phase 3 Round 2: Principled Epistemic-Pragmatic V2 (medium & xhigh + budget forcing)
and Symmetric Judge V2 on disagreements with ordinary-med-2048.
"""

import argparse
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "src"), str(ROOT / "scripts/general_nli"), str(ROOT / "scripts/generalization")]

from ab_factcheck.common import LABELS
import engine as eng
from final_eval import encoded, publish
import phase2_ablations as p2
import phase3_methods as p3
import prompts as pr
from study import lines, read


def run_judge_v2(panel_name, tag_a, tag_b, devices, effort="medium", budget=2048):
    rows, gold = eng.load_panel(panel_name)
    dir_a = eng.RES_OUT / "runs" / panel_name / tag_a
    dir_b = eng.RES_OUT / "runs" / panel_name / tag_b
    recs_a = eng.index(lines(dir_a / "records.jsonl"))
    rout_a = read(dir_a / "routing.json")
    recs_b = eng.index(lines(dir_b / "records.jsonl"))
    rout_b = read(dir_b / "routing.json")
    preds_a = eng.predictions_from_records(recs_a, rout_a, use_forced=True)
    preds_b = eng.predictions_from_records(recs_b, rout_b, use_forced=True)

    disagree_ids = sorted(k for k in rows if preds_a[k] != preds_b[k])
    print(f"\n[Judge V2 ({effort})] {panel_name}: {tag_a} vs {tag_b} -> {len(disagree_ids)}/{len(rows)} disagreements", flush=True)
    final_preds = preds_a.copy()
    if disagree_ids:
        judge_msgs = {}
        for k in disagree_ids:
            ra = recs_a[rout_a[k][0]] if rout_a[k] else {"text": ""}
            rb = recs_b[rout_b[k][0]] if rout_b[k] else {"text": ""}
            judge_msgs[k] = pr.build_judge_messages(
                rows[k]["claim"],
                rows[k]["evidence"],
                preds_a[k],
                p3.extract_argument(ra),
                preds_b[k],
                p3.extract_argument(rb),
                version="v2",
            )
        ce_to_id = {(rows[k]["claim"], rows[k]["evidence"]): k for k in disagree_ids}

        def build_jmsg(c, e):
            k = ce_to_id.get((c, e))
            if k is not None:
                return judge_msgs[k]
            for ck in disagree_ids:
                if rows[ck]["claim"] == c:
                    ra = recs_a[rout_a[ck][0]] if rout_a[ck] else {"text": ""}
                    rb = recs_b[rout_b[ck][0]] if rout_b[ck] else {"text": ""}
                    return pr.build_judge_messages(
                        c, e, preds_a[ck], p3.extract_argument(ra), preds_b[ck], p3.extract_argument(rb), version="v2"
                    )
            raise ValueError("Unmatched judge item")

        jdir = eng.RES_OUT / "runs" / panel_name / f"judge_v2-{effort}-{tag_a}__vs__{tag_b}"
        spec = dict(budget=budget, thinking=True, reasoning_effort=effort, force_close_think=True, probe_logprobs=True, batch=24)
        bs = min(41, max(1, math.ceil(len(disagree_ids) / len(devices))))
        jrecs, jrout = eng.run_chat_job([rows[k] for k in disagree_ids], build_jmsg, spec, devices, jdir, block_size=bs)
        jpreds = eng.predictions_from_records(jrecs, jrout, use_forced=True)
        for k in disagree_ids:
            if jpreds[k] in LABELS:
                final_preds[k] = jpreds[k]

    sc = eng.score_panel(gold, final_preds)
    print(eng.format_score_line(f"{panel_name}/JUDGE_V2({len(disagree_ids)})", sc), flush=True)
    return final_preds, sc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[0, 2, 3, 4, 5])
    a = p.parse_args()
    t0 = time.monotonic()

    # 1. epistemic_v2 at medium (2048 + BF) on pilot + public + folio
    spec_med = dict(budget=2048, thinking=True, reasoning_effort="medium", force_close_think=True, probe_logprobs=True, batch=24, block_size=41)
    print("\n================ P3-R2 STEP 1: epistemic_v2-med-2048 (pilot + public + folio) ================", flush=True)
    for pn in ("pilot", "public", "folio"):
        p2.run_config_on_panel("epistemic_v2-med-2048", pn, "epistemic_v2", spec_med, a.devices)

    # 2. epistemic_v2 at xhigh (3072 + BF) on pilot + public
    spec_xh = dict(budget=3072, thinking=True, reasoning_effort="xhigh", force_close_think=True, probe_logprobs=True, batch=24, block_size=41)
    print("\n================ P3-R2 STEP 2: epistemic_v2-xhigh-3072 (pilot + public) ================", flush=True)
    for pn in ("pilot", "public"):
        p2.run_config_on_panel("epistemic_v2-xhigh-3072", pn, "epistemic_v2", spec_xh, a.devices)

    # 3. Symmetric Judge V2 on ordinary-med-2048 vs epistemic_v2-xhigh-3072 (pilot + public)
    print("\n================ P3-R2 STEP 3: judge_v2 on ordinary-med vs epistemic_v2-xhigh ================", flush=True)
    for pn in ("pilot", "public"):
        run_judge_v2(pn, "ordinary-med-2048", "epistemic_v2-xhigh-3072", a.devices, effort="medium", budget=2048)

    # 4. Also test judge_v2 on ordinary-med-2048 vs epistemic_v2-med-2048 (pilot + public + folio)
    print("\n================ P3-R2 STEP 4: judge_v2 on ordinary-med vs epistemic_v2-med ================", flush=True)
    for pn in ("pilot", "public", "folio"):
        run_judge_v2(pn, "ordinary-med-2048", "epistemic_v2-med-2048", a.devices, effort="medium", budget=2048)

    print(f"\nFinished Phase 3 Round 2 in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
