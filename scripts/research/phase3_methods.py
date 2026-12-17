"""Phase 3 Generalizable Reasoning Methods:
1. Symmetric Disagreement Adjudicator (Debate / Judge between 2 complementary readers)
2. 3-Perspective Symmetric Committee (Pragmatic + Balanced + Epistemic, with lazy 2+1 routing)
3. Bidirectional Binary Entailment Decomposition (Proof-of-C vs Proof-of-not-C)
4. Multi-Path Self-Consistency (Qwen3.8 recommended sampling, n=3/5)
"""

import argparse
from collections import Counter
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "src"), str(ROOT / "scripts/general_nli"), str(ROOT / "scripts/generalization")]

from ab_factcheck.common import LABELS
import engine as eng
from final_eval import encoded, publish
import prompts as pr
from study import INVALID, lines, read


def extract_argument(record, max_chars=450):
    """Extract a concise, clean argument summary from a model record for symmetric adjudication."""
    txt = record.get("text", "")
    if "</think>" in txt:
        think_part, after = txt.split("</think>", 1)
        # Check if there is a concise non-FINAL reason line after </think>
        after_lines = [
            ln.strip()
            for ln in after.strip().splitlines()
            if ln.strip() and not re.match(r"^\s*[*`]*FINAL\s*:", ln, re.I)
        ]
        if after_lines:
            return " ".join(after_lines)[:max_chars]
        # Otherwise take the conclusive tail of <think>, stripping format boilerplate
        clean = re.sub(r"(?i)(need|ensure|user says|final line|exactly one line|output only|no extra).*$", "", think_part[-700:]).strip()
        return clean[-max_chars:] if clean else think_part[-max_chars:].strip()
    # Truncated think trace: take last substantive portion
    return txt[-max_chars:].strip()


def run_symmetric_judge(panel_name, tag_a, tag_b, devices, effort="medium", budget=2048, out_tag=None):
    """Run symmetric disagreement adjudication whenever Reader A and Reader B disagree."""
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
    print(f"\n[Symmetric Judge] {panel_name}: {tag_a} vs {tag_b} -> {len(disagree_ids)}/{len(rows)} disagreements", flush=True)

    final_preds = preds_a.copy()
    if disagree_ids:
        # Build judge requests ONLY on disagreements (keeping single-item isolation!)
        judge_rows = []
        judge_msgs_map = {}
        for k in disagree_ids:
            rec_a = recs_a[rout_a[k][0]] if rout_a[k] else {"text": ""}
            rec_b = recs_b[rout_b[k][0]] if rout_b[k] else {"text": ""}
            arg_a = extract_argument(rec_a)
            arg_b = extract_argument(rec_b)
            judge_msgs_map[k] = pr.build_judge_messages(
                rows[k]["claim"], rows[k]["evidence"], preds_a[k], arg_a, preds_b[k], arg_b
            )
            judge_rows.append(rows[k])

        name = out_tag or f"judge-{effort}-{tag_a}__vs__{tag_b}"
        jdir = eng.RES_OUT / "runs" / panel_name / name
        # Build messages by matching claim+evidence back to id
        ce_to_id = {(rows[k]["claim"], rows[k]["evidence"]): k for k in disagree_ids}

        def build_jmsg(c, e):
            k = ce_to_id.get((c, e))
            if k is not None:
                return judge_msgs_map[k]
            # Fallback if evidence was windowed: use trimmed evidence with same arguments
            for cand_k in disagree_ids:
                if rows[cand_k]["claim"] == c:
                    rec_a = recs_a[rout_a[cand_k][0]] if rout_a[cand_k] else {"text": ""}
                    rec_b = recs_b[rout_b[cand_k][0]] if rout_b[cand_k] else {"text": ""}
                    return pr.build_judge_messages(c, e, preds_a[cand_k], extract_argument(rec_a), preds_b[cand_k], extract_argument(rec_b))
            raise ValueError("Unmatched judge request")

        spec = dict(
            budget=budget,
            thinking=True,
            reasoning_effort=effort,
            force_close_think=True,
            probe_logprobs=True,
            batch=24,
        )
        bs = max(1, math.ceil(len(judge_rows) / len(devices)))
        jrecs, jrout = eng.run_chat_job(judge_rows, build_jmsg, spec, devices, jdir, block_size=min(64, bs))
        jpreds = eng.predictions_from_records(jrecs, jrout, use_forced=True)
        for k in disagree_ids:
            if jpreds[k] in LABELS:
                final_preds[k] = jpreds[k]

    sc = eng.score_panel(gold, final_preds)
    sa = eng.score_panel(gold, preds_a)
    sb = eng.score_panel(gold, preds_b)
    print(eng.format_score_line(f"{panel_name}/{tag_a}", sa))
    print(eng.format_score_line(f"{panel_name}/{tag_b}", sb))
    print(eng.format_score_line(f"{panel_name}/JUDGE({len(disagree_ids)})", sc))
    return final_preds, sc


def eval_committee_3(panel_name, tag1, tag2, tag3, tie_break="first"):
    """Offline symmetric 3-perspective majority vote (with tie-break to median reader)."""
    _, gold = eng.load_panel(panel_name)
    preds = []
    for tag in (tag1, tag2, tag3):
        d = eng.RES_OUT / "runs" / panel_name / tag
        recs = eng.index(lines(d / "records.jsonl"))
        rout = read(d / "routing.json")
        preds.append(eng.predictions_from_records(recs, rout, use_forced=True))
    p1, p2, p3 = preds
    out = {}
    ties = 0
    for k in gold:
        votes = [p1[k], p2[k], p3[k]]
        c = Counter(votes)
        top_lbl, top_cnt = c.most_common(1)[0]
        if top_cnt >= 2:
            out[k] = top_lbl
        else:
            ties += 1
            out[k] = p2[k] if tie_break == "second" else (p1[k] if tie_break == "first" else p3[k])
    sc = eng.score_panel(gold, out)
    print(eng.format_score_line(f"{panel_name}/3vote({tag1[:6]},{tag2[:6]},{tag3[:6]})", sc), f"ties={ties}")
    return out, sc


def run_self_consistency(panel_name, mode, devices, n_samples=3, temp=0.6, effort="medium", budget=2048):
    """Run multi-path self-consistency (shared KV prefix via vLLM n=n_samples)."""
    rows, gold = eng.load_panel(panel_name)
    tag = f"sc{n_samples}-t{temp}-{mode}-{effort}-{budget}"
    out_dir = eng.RES_OUT / "runs" / panel_name / tag
    spec = dict(
        budget=budget,
        thinking=True,
        reasoning_effort=effort,
        temperature=temp,
        top_p=0.95,
        top_k=20,
        seed=42,
        n=n_samples,
        force_close_think=True,
        probe_logprobs=True,
        batch=16,
    )
    bs = 41 if panel_name != "anli_r3_dev" else 51
    recs, routing = eng.run_chat_job(
        list(rows.values()),
        lambda c, e: pr.build_messages(mode, c, e),
        spec,
        devices,
        out_dir,
        block_size=bs,
    )
    preds = {}
    for item_id, wids in routing.items():
        if len(wids) != 1:
            preds[item_id] = INVALID
            continue
        rec = recs[wids[0]]
        samples = rec.get("samples", [rec])
        votes = [eng.extract_label(s, use_forced=True) for s in samples]
        valid_votes = [v for v in votes if v in LABELS]
        if not valid_votes:
            preds[item_id] = INVALID
            continue
        c = Counter(valid_votes)
        top_cnt = c.most_common(1)[0][1]
        tied = [lbl for lbl, cnt in c.items() if cnt == top_cnt]
        if len(tied) == 1:
            preds[item_id] = tied[0]
        else:
            # Break tie by mean softmax probability across samples
            avg_p = {lbl: 0.0 for lbl in tied}
            for s in samples:
                prb = eng.probs_from_logprobs(s.get("probed_logprobs") or s.get("forced_logprobs"))
                if prb:
                    for lbl in tied:
                        avg_p[lbl] += prb[lbl]
            preds[item_id] = max(tied, key=lambda l: avg_p[l])
    sc = eng.score_panel(gold, preds)
    print(eng.format_score_line(f"{panel_name}/{tag}", sc), flush=True)
    publish(eng.RES_REP / "runs" / panel_name / f"{tag}.json", encoded({"tag": tag, "score": sc}))
    return preds, sc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--action", choices=["judge", "committee3", "sc"], required=True)
    p.add_argument("--panels", nargs="+", default=["pilot", "public", "folio"])
    p.add_argument("--tags", nargs="+", default=[])
    p.add_argument("--mode", default="balanced")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--temp", type=float, default=0.6)
    p.add_argument("--effort", default="medium")
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--devices", type=int, nargs="+", default=[0, 2, 3, 4, 5])
    a = p.parse_args()
    if a.action == "committee3":
        for pn in a.panels:
            eval_committee_3(pn, a.tags[0], a.tags[1], a.tags[2], tie_break="second")
    elif a.action == "judge":
        for pn in a.panels:
            run_symmetric_judge(pn, a.tags[0], a.tags[1], a.devices, effort=a.effort, budget=a.budget)
    elif a.action == "sc":
        for pn in a.panels:
            run_self_consistency(pn, a.mode, a.devices, n_samples=a.n, temp=a.temp, effort=a.effort, budget=a.budget)
