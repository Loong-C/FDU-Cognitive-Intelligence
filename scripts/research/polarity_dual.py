"""Polarity-Dual Verification (PDV):
Exploits the universal logical duality E |= C  <=>  E refutes (not C)
using only the single item's (claim, evidence) and the frozen Qwen3.8-27B base model.

Steps (strictly single-item, domain-general):
1. Claim-only grammatical negation: generate exact logical negation neg(C) from C alone
   (evidence is NEVER shown to the negator).
2. Evaluate verifier f on both (E, C) and (E, neg(C)).
3. If f(E, C) == flip(f(E, neg(C))), accept immediately (dually consistent).
4. On any logical duality violation, resolve either via:
   - conservative/intersection rule (for ablation), or
   - Symmetric Dual-Consistency Adjudicator seeing both (C, arg_pos) and (neg(C), arg_neg).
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
from study import INVALID, lines, read

FLIP = {
    "SUPPORTS": "REFUTES",
    "REFUTES": "SUPPORTS",
    "NOT ENOUGH INFO": "NOT ENOUGH INFO",
    INVALID: INVALID,
}

NEGATOR_SYSTEM = (
    "You convert an English statement into its exact logical negation. "
    "Preserve all entities, dates, numbers, and qualifiers verbatim, changing only the truth polarity "
    "so that the negated statement is true if and only if the original statement is false. "
    "If the original statement is already negative, make it positive (remove the negation). "
    "Output ONLY the single negated statement, with no explanation, quotes, or prefix."
)

DUAL_JUDGE_SYSTEM = """You are a senior logic and NLI adjudicator resolving a logical inconsistency.
An earlier reader evaluated both a CLAIM and its logical NEGATION against the same PREMISE, and gave logically incompatible verdicts (since if a premise supports C it must refute not-C, if it refutes C it must support not-C, and if C is undetermined then not-C must also be undetermined).

Using only the PREMISE and ordinary English meaning (no external facts about specific people or events):
- Check carefully whether the PREMISE genuinely establishes the CLAIM (SUPPORTS) or genuinely establishes its NEGATION (REFUTES), or leaves both open (NOT ENOUGH INFO).
- Watch especially for false-bias traps: when a reader says REFUTES for a positive claim merely because the premise mentions a different named person, an unconfirmed plan/notice, a disputed/rumored report, an uninspected subset, or a different year, yet cannot prove the negated claim as SUPPORTS, the true verdict is NOT ENOUGH INFO.
- Conversely, if the premise genuinely proves either the claim or its negation via direct facts, clear paraphrases, everyday idioms/understatements, arithmetic, role substitution in a single described event, or valid logical deduction (never affirming the consequent A->B => B->A), choose that decisive label.

Write one concise sentence identifying which reading is logically sound for the ORIGINAL CLAIM, then end with a final line: FINAL: SUPPORTS, FINAL: REFUTES, or FINAL: NOT ENOUGH INFO."""


def build_negator_messages(claim):
    return [
        {"role": "system", "content": NEGATOR_SYSTEM},
        {"role": "user", "content": f"STATEMENT:\n{claim}"},
    ]


def build_dual_judge_messages(claim, neg_claim, evidence, pos_label, pos_arg, neg_label, neg_arg):
    user = (
        f"PREMISE:\n{evidence}\n\n"
        f"ORIGINAL CLAIM (C):\n{claim}\n\n"
        f"NEGATED CLAIM (not-C):\n{neg_claim}\n\n"
        f"READING ON C: {pos_label}\n"
        f"ARGUMENT ON C: {pos_arg}\n\n"
        f"READING ON not-C: {neg_label} (implies {FLIP[neg_label]} for C)\n"
        f"ARGUMENT ON not-C: {neg_arg}"
    )
    return [
        {"role": "system", "content": DUAL_JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]


def generate_negations(panel_name, devices):
    """Generate claim-only logical negations using frozen base model (non-thinking, greedy)."""
    rows, _ = eng.load_panel(panel_name)
    out_dir = eng.RES_OUT / "negations" / panel_name
    cache_file = out_dir / "negations.json"
    if cache_file.exists():
        data = read(cache_file)
        if set(data.keys()) == set(rows.keys()):
            return data

    # Build claim-only dummy rows (evidence="" so evidence is NEVER passed!)
    claim_only_rows = [{"id": k, "claim": r["claim"], "evidence": ""} for k, r in sorted(rows.items())]
    spec = dict(budget=96, thinking=False, temperature=0.0, seed=42, batch=32)
    bs = min(64, max(1, math.ceil(len(claim_only_rows) / len(devices))))
    recs, routing = eng.run_chat_job(
        claim_only_rows,
        lambda c, _e: build_negator_messages(c),
        spec,
        devices,
        out_dir / "run",
        block_size=bs,
    )
    negs = {}
    for k, wids in routing.items():
        txt = recs[wids[0]]["text"].strip().strip('"').strip()
        if not txt:
            txt = "It is not the case that " + rows[k]["claim"]
        negs[k] = txt
    publish(cache_file, encoded(negs))
    return negs


def run_pdv(panel_name, mode, effort, budget, devices, *, base_tag=None):
    """Run Polarity-Dual Verification for (mode, effort, budget) on panel_name."""
    rows, gold = eng.load_panel(panel_name)
    negs = generate_negations(panel_name, devices)

    pos_tag = base_tag or f"{mode}-{effort}-{budget}"
    pos_dir = eng.RES_OUT / "runs" / panel_name / pos_tag
    spec = dict(
        budget=budget,
        thinking=True,
        reasoning_effort=effort,
        force_close_think=True,
        probe_logprobs=True,
        batch=24,
    )
    bs = 51 if panel_name == "anli_r3_dev" else 41

    # 1. Positive pass (reuses existing run if already computed!)
    pos_recs, pos_rout = eng.run_chat_job(
        list(rows.values()),
        lambda c, e: pr.build_messages(mode, c, e),
        spec,
        devices,
        pos_dir,
        block_size=bs,
    )
    pos_preds = eng.predictions_from_records(pos_recs, pos_rout, use_forced=True)

    # 2. Negated pass
    neg_tag = f"{pos_tag}__neg"
    neg_dir = eng.RES_OUT / "runs" / panel_name / neg_tag
    neg_rows = [{"id": k, "claim": negs[k], "evidence": r["evidence"]} for k, r in sorted(rows.items())]
    neg_recs, neg_rout = eng.run_chat_job(
        neg_rows,
        lambda c, e: pr.build_messages(mode, c, e),
        spec,
        devices,
        neg_dir,
        block_size=bs,
    )
    neg_preds = eng.predictions_from_records(neg_recs, neg_rout, use_forced=True)

    # 3. Analyze consistency & build ablations
    violations = sorted(k for k in rows if pos_preds[k] != FLIP[neg_preds[k]])
    print(f"\n[PDV {pos_tag}] {panel_name}: {len(violations)}/{len(rows)} duality violations", flush=True)

    # Ablation A: Intersection / conservative (any violation -> NEI)
    pred_inter = {k: (pos_preds[k] if pos_preds[k] == FLIP[neg_preds[k]] else "NOT ENOUGH INFO") for k in rows}
    # Ablation B: False-bias-only fix (if (REF, NEI) -> NEI; if (NEI, SUP) -> REF; else keep pos)
    pred_fb_sym = {}
    for k in rows:
        a, b = pos_preds[k], neg_preds[k]
        if a == FLIP[b]:
            pred_fb_sym[k] = a
        elif a == "REFUTES" and b == "NOT ENOUGH INFO":
            pred_fb_sym[k] = "NOT ENOUGH INFO"
        elif a == "NOT ENOUGH INFO" and b == "SUPPORTS":
            pred_fb_sym[k] = "REFUTES"
        elif a == "SUPPORTS" and b == "NOT ENOUGH INFO":
            pred_fb_sym[k] = "NOT ENOUGH INFO"
        elif a == "NOT ENOUGH INFO" and b == "REFUTES":
            pred_fb_sym[k] = "SUPPORTS"
        else:
            pred_fb_sym[k] = "NOT ENOUGH INFO"

    # 4. Dual-Consistency Adjudicator on violations ONLY
    pred_adj = pos_preds.copy()
    if violations:
        jmsgs = {}
        for k in violations:
            pa = p3.extract_argument(pos_recs[pos_rout[k][0]]) if pos_rout[k] else ""
            na = p3.extract_argument(neg_recs[neg_rout[k][0]]) if neg_rout[k] else ""
            jmsgs[k] = build_dual_judge_messages(
                rows[k]["claim"], negs[k], rows[k]["evidence"], pos_preds[k], pa, neg_preds[k], na
            )
        ce_to_id = {(rows[k]["claim"], rows[k]["evidence"]): k for k in violations}

        def build_dj(c, e):
            k = ce_to_id.get((c, e))
            if k is not None:
                return jmsgs[k]
            for ck in violations:
                if rows[ck]["claim"] == c:
                    pa = p3.extract_argument(pos_recs[pos_rout[ck][0]]) if pos_rout[ck] else ""
                    na = p3.extract_argument(neg_recs[neg_rout[ck][0]]) if neg_rout[ck] else ""
                    return build_dual_judge_messages(c, negs[ck], e, pos_preds[ck], pa, neg_preds[ck], na)
            raise ValueError("Unmatched dual judge item")

        jdir = eng.RES_OUT / "runs" / panel_name / f"pdv_judge-{pos_tag}"
        jspec = dict(budget=2048, thinking=True, reasoning_effort="medium", force_close_think=True, probe_logprobs=True, batch=24)
        jbs = min(41, max(1, math.ceil(len(violations) / len(devices))))
        jrecs, jrout = eng.run_chat_job([rows[k] for k in violations], build_dj, jspec, devices, jdir, block_size=jbs)
        jpreds = eng.predictions_from_records(jrecs, jrout, use_forced=True)
        for k in violations:
            if jpreds[k] in LABELS:
                pred_adj[k] = jpreds[k]

    s_pos = eng.score_panel(gold, pos_preds)
    s_neg_flip = eng.score_panel(gold, {k: FLIP[v] for k, v in neg_preds.items()})
    s_inter = eng.score_panel(gold, pred_inter)
    s_fbsym = eng.score_panel(gold, pred_fb_sym)
    s_adj = eng.score_panel(gold, pred_adj)
    print(eng.format_score_line(f"{panel_name}/{pos_tag}[pos]", s_pos))
    print(eng.format_score_line(f"{panel_name}/{pos_tag}[flip_neg]", s_neg_flip))
    print(eng.format_score_line(f"{panel_name}/PDV-inter({len(violations)})", s_inter))
    print(eng.format_score_line(f"{panel_name}/PDV-sym({len(violations)})", s_fbsym))
    print(eng.format_score_line(f"{panel_name}/PDV-judge({len(violations)})", s_adj), flush=True)

    # Violation breakdown
    v_pairs = Counter((gold[k]["label"][:3], pos_preds[k][:3], neg_preds[k][:3]) for k in violations)
    print(f"  Violation breakdown (gold,pos,neg): {dict(v_pairs.most_common(10))}", flush=True)
    out = {
        "panel": panel_name,
        "base_tag": pos_tag,
        "violations": len(violations),
        "pos": s_pos,
        "flip_neg": s_neg_flip,
        "inter": s_inter,
        "sym": s_fbsym,
        "judge": s_adj,
    }
    publish(eng.RES_REP / "runs" / panel_name / f"pdv-{pos_tag}.json", encoded(out))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panels", nargs="+", default=["pilot", "public"])
    p.add_argument("--mode", default="epistemic_v2")
    p.add_argument("--effort", default="medium")
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--base-tag", default=None)
    p.add_argument("--devices", type=int, nargs="+", default=[0, 2, 3, 4, 5])
    a = p.parse_args()
    for pn in a.panels:
        run_pdv(pn, a.mode, a.effort, a.budget, a.devices, base_tag=a.base_tag)
