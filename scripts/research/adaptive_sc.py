"""Adaptive Self-Consistency (ASC) and Lazy Multi-Effort Committee helpers.

All methods are strictly single-item isolated, deterministic given seed, and
preserve exact token/call accounting for fair efficiency comparison.
"""

from collections import Counter
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(ROOT / "src"),
    str(ROOT / "scripts/general_nli"),
    str(ROOT / "scripts/generalization"),
]

from ab_factcheck.common import LABELS
import engine as eng
import prompts as pr
from study import INVALID, lines, read


def vote_samples(samples, *, use_forced=True):
    """Symmetric majority vote over a list of sample dicts; breaks ties by mean prob."""
    votes = [eng.extract_label(s, use_forced=use_forced) for s in samples]
    valid = [v for v in votes if v in LABELS]
    if not valid:
        return INVALID
    c = Counter(valid)
    top_cnt = c.most_common(1)[0][1]
    tied = [lbl for lbl, cnt in c.items() if cnt == top_cnt]
    if len(tied) == 1:
        return tied[0]
    avg_p = {lbl: 0.0 for lbl in tied}
    for s in samples:
        prb = eng.probs_from_logprobs(s.get("probed_logprobs") or s.get("forced_logprobs"))
        if prb:
            for lbl in tied:
                avg_p[lbl] += prb[lbl]
    return max(tied, key=lambda l: (avg_p[l], -LABELS.index(l)))


def adaptive_sc_predict(samples, *, initial_k=3, max_k=5, use_forced=True):
    """Exact Adaptive Self-Consistency (Aggarwal et al. 2023):
    Stop after initial_k if unanimous; otherwise consume up to max_k samples.
    Returns (predicted_label, used_samples, used_completion_tokens).
    """
    first = samples[:initial_k]
    v_first = [eng.extract_label(s, use_forced=use_forced) for s in first]
    if len(first) == initial_k and len(set(v_first)) == 1 and v_first[0] in LABELS:
        toks = sum(s.get("completion_tokens", 0) for s in first)
        return v_first[0], len(first), toks
    used = samples[:max_k]
    toks = sum(s.get("completion_tokens", 0) for s in used)
    return vote_samples(used, use_forced=use_forced), len(used), toks


def lazy_3vote_combine(preds_a, preds_b, preds_c_on_disagree, *, tie_break="a"):
    """Exact lazy 3-way majority vote:
    When A == B, mathematically Maj(A, B, C) == A without calling C.
    When A != B, calls C; if C matches A or B, that label wins (2-1); if 3-way tie, uses tie_break.
    """
    out = {}
    ties = 0
    for k in preds_a:
        a, b = preds_a[k], preds_b[k]
        if a == b:
            out[k] = a
            continue
        c = preds_c_on_disagree.get(k, INVALID)
        if c == a:
            out[k] = a
        elif c == b:
            out[k] = b
        else:
            ties += 1
            out[k] = a if tie_break == "a" else (b if tie_break == "b" else (c if c in LABELS else a))
    return out, ties


def run_sc_panel(panel_name, mode, devices, *, n_samples=5, temp=0.6, effort="medium", budget=3072, batch=8):
    """Run n-sample Self-Consistency on a panel and report SC-3, ASC(3->5), SC-5, and entropy stats."""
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
        batch=batch,
    )
    bs = 41
    recs, routing = eng.run_chat_job(
        list(rows.values()),
        lambda c, e: pr.build_messages(mode, c, e),
        spec,
        devices,
        out_dir,
        block_size=bs,
    )

    p_sc1, p_sc3, p_asc, p_sc5 = {}, {}, {}, {}
    asc_calls, asc_toks, all_toks = [], [], []
    unanimous_3 = 0
    for item_id, wids in routing.items():
        if len(wids) != 1:
            p_sc1[item_id] = p_sc3[item_id] = p_asc[item_id] = p_sc5[item_id] = INVALID
            continue
        samples = recs[wids[0]].get("samples", [recs[wids[0]]])
        p_sc1[item_id] = vote_samples(samples[:1])
        p_sc3[item_id] = vote_samples(samples[:3])
        lbl_asc, u_calls, u_toks = adaptive_sc_predict(samples, initial_k=3, max_k=n_samples)
        p_asc[item_id] = lbl_asc
        asc_calls.append(u_calls)
        asc_toks.append(u_toks)
        if u_calls == 3:
            unanimous_3 += 1
        p_sc5[item_id] = vote_samples(samples[:n_samples])
        all_toks.append(sum(s.get("completion_tokens", 0) for s in samples[:n_samples]))

    n_items = max(1, len(routing))
    print(f"\n--- {panel_name}/{tag} (3/3 unanimous: {unanimous_3}/{n_items} = {unanimous_3/n_items:.1%}, ASC avg_calls={sum(asc_calls)/n_items:.2f}, ASC avg_tok={sum(asc_toks)/n_items:.0f}, SC5 avg_tok={sum(all_toks)/n_items:.0f}) ---", flush=True)
    results = {}
    for label, preds in [("SC1", p_sc1), ("SC3", p_sc3), ("ASC(3->5)", p_asc), (f"SC{n_samples}", p_sc5)]:
        sc = eng.score_panel(gold, preds)
        results[label] = sc
        print("  " + eng.format_score_line(f"{panel_name}/{label}", sc), flush=True)
    return results, p_asc, p_sc5
