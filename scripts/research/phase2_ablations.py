"""Phase 2 Controlled Diagnostic & Ablation Experiments.

Exp 1: Pure Budget Forcing (</think> continuation) on sealed baseline INVALID traces
       for dev (57) and public (9).
Exp 2: Baseline ordinary-think (xhigh, 3072, greedy) WITH budget-forcing & logprobs
       on expanded external dev panels: anli_r3_dev (301) and folio (204).
Exp 3: Reasoning effort & Prompt design ablations on pilot (183) + public (192) + folio (204):
       - ordinary (medium, 2048, budget-forcing + logprobs)
       - ordinary (low, 1536, budget-forcing + logprobs)
       - audit (medium, 2048, budget-forcing + logprobs)
       - balanced (medium, 2048, budget-forcing + logprobs)
       - bi_verify (medium, 2048, budget-forcing + logprobs)
       - cot_concise (non-thinking, 512, logprobs)
"""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "scripts/general_nli"), str(ROOT / "scripts/generalization")]

from assess import public_baseline
from budgeted_judge import TOKENIZER_DIR, load_tokenizer
import engine as eng
from final_eval import encoded, publish
import prompts as pr
from study import INVALID, OLD, OUT as GEN_OUT, digest, index, lines, read

FORCE_SUFFIX = "\n\nConsidering the token limit, I must conclude now and give the final verdict.\n</think>\n\nFINAL:"


def exp1_budget_forcing_sealed(devices):
    """Test pure </think> budget forcing on sealed baseline INVALID traces (dev 57 + public 9)."""
    print("\n================ EXP 1: PURE BUDGET FORCING ON SEALED BASELINE INVALIDS ================", flush=True)
    tok, _ = load_tokenizer(TOKENIZER_DIR)

    # 1a. DEV (57 invalids)
    dev_in, dev_gold = eng.load_panel("dev")
    dev_base = {r["id"]: r["predicted_label"] for r in lines(OLD / "predictions.jsonl") if r["id"] in dev_in}
    primary_dev_rec = {
        r["id"]: r
        for r in lines(ROOT / "outputs/general_nli/final/method/primary/responses.jsonl")
        if r["id"] in dev_in and dev_base[r["id"]] == INVALID
    }
    raw_reqs_dev = []
    for k, rec in sorted(primary_dev_rec.items()):
        msgs = pr.build_messages("ordinary", dev_in[k]["claim"], dev_in[k]["evidence"])
        p_txt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort="xhigh"
        )
        # Trim slightly if needed so <= 6140 tokens
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        s_ids = tok.encode(FORCE_SUFFIX, add_special_tokens=False)
        g_ids = tok.encode(rec["text"], add_special_tokens=False)
        avail = eng.MAX_MODEL_LEN - 4 - len(p_ids) - len(s_ids)
        if len(g_ids) > avail:
            g_ids = g_ids[:avail]
        full_prompt = p_txt + tok.decode(g_ids, skip_special_tokens=False) + FORCE_SUFFIX
        raw_reqs_dev.append({"id": k, "prompt": full_prompt})

    dev_forced_recs = eng.run_raw_job(
        raw_reqs_dev,
        {"budget": 1, "final_choice": True, "logprobs": 3, "batch": 64},
        devices,
        eng.RES_OUT / "exp1_bf_sealed/dev",
    )
    dev_pred_bf = dev_base.copy()
    for k, rec in dev_forced_recs.items():
        dev_pred_bf[k] = eng.extract_label(rec, final_choice=True)

    # 1b. PUBLIC (9 invalids)
    pub_in, pub_gold = eng.load_panel("public")
    pub_base = public_baseline()
    pub_base_rec = {}
    for sub, prefix, run_name in [("public_panel", "dev_", "full"), ("long_public", "", "long")]:
        inp = ROOT / "outputs/general_nli" / sub / (prefix + "input.jsonl")
        resp = ROOT / "outputs/general_nli/27b" / ("ordinary-think-" + run_name) / "responses.jsonl"
        rmap = {r["id"]: r for r in lines(resp)}
        for row in lines(inp):
            key = digest(row["evidence"] + "\0" + row["claim"])[:24]
            pub_base_rec[key] = rmap[row["id"]]

    raw_reqs_pub = []
    for k, lbl in sorted(pub_base.items()):
        if lbl != INVALID:
            continue
        msgs = pr.build_messages("ordinary", pub_in[k]["claim"], pub_in[k]["evidence"])
        p_txt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort="xhigh"
        )
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        s_ids = tok.encode(FORCE_SUFFIX, add_special_tokens=False)
        g_ids = tok.encode(pub_base_rec[k]["text"], add_special_tokens=False)
        avail = eng.MAX_MODEL_LEN - 4 - len(p_ids) - len(s_ids)
        if len(g_ids) > avail:
            g_ids = g_ids[:avail]
        raw_reqs_pub.append({"id": k, "prompt": p_txt + tok.decode(g_ids, skip_special_tokens=False) + FORCE_SUFFIX})

    pub_forced_recs = eng.run_raw_job(
        raw_reqs_pub,
        {"budget": 1, "final_choice": True, "logprobs": 3, "batch": 64},
        devices,
        eng.RES_OUT / "exp1_bf_sealed/public",
    )
    pub_pred_bf = pub_base.copy()
    for k, rec in pub_forced_recs.items():
        pub_pred_bf[k] = eng.extract_label(rec, final_choice=True)

    # Report
    s_dev_base = eng.score_panel(dev_gold, dev_base)
    s_dev_bf = eng.score_panel(dev_gold, dev_pred_bf)
    s_pub_base = eng.score_panel(pub_gold, pub_base)
    s_pub_bf = eng.score_panel(pub_gold, pub_pred_bf)

    dev_inv_ok = sum(dev_pred_bf[k] == dev_gold[k]["label"] for k in primary_dev_rec)
    pub_inv_ok = sum(pub_pred_bf[r["id"]] == pub_gold[r["id"]]["label"] for r in raw_reqs_pub)
    print(eng.format_score_line("dev/base_raw", s_dev_base))
    print(eng.format_score_line("dev/base+budget_force", s_dev_bf))
    print(
        f"  dev invalids recovered: {dev_inv_ok}/{len(primary_dev_rec)} "
        f"pred_dist={dict(Counter(dev_pred_bf[k] for k in primary_dev_rec))}"
    )
    print(eng.format_score_line("public/base_raw", s_pub_base))
    print(eng.format_score_line("public/base+budget_force", s_pub_bf))
    print(
        f"  public invalids recovered: {pub_inv_ok}/{len(raw_reqs_pub)} "
        f"pred_dist={dict(Counter(pub_pred_bf[r['id']] for r in raw_reqs_pub))}"
    )
    for r in raw_reqs_pub:
        k = r["id"]
        print(f"    pub inv {pub_gold[k]['source']:<7} gold={pub_gold[k]['label']:<15} bf={pub_pred_bf[k]:<15}")

    res = {
        "dev": {"base": s_dev_base, "budget_force": s_dev_bf, "inv_ok": dev_inv_ok, "inv_n": len(primary_dev_rec)},
        "public": {"base": s_pub_base, "budget_force": s_pub_bf, "inv_ok": pub_inv_ok, "inv_n": len(raw_reqs_pub)},
    }
    publish(eng.RES_REP / "exp1_budget_forcing.json", encoded(res))
    return res


def run_config_on_panel(tag, panel_name, mode, spec, devices):
    rows_map, gold_map = eng.load_panel(panel_name)
    out_dir = eng.RES_OUT / "runs" / panel_name / tag
    bs = 51 if panel_name == "anli_r3_dev" else int(spec.get("block_size", 40))
    recs, routing = eng.run_chat_job(
        list(rows_map.values()),
        lambda c, e: pr.build_messages(mode, c, e, choice=bool(spec.get("choice", False))),
        spec,
        devices,
        out_dir,
        block_size=bs,
    )
    pred_raw = eng.predictions_from_records(recs, routing, choice=bool(spec.get("choice", False)), use_forced=False)
    pred_bf = eng.predictions_from_records(recs, routing, choice=bool(spec.get("choice", False)), use_forced=True)
    s_raw = eng.score_panel(gold_map, pred_raw)
    s_bf = eng.score_panel(gold_map, pred_bf)
    toks = [r["completion_tokens"] for r in recs.values()]
    usage = {"n_calls": len(recs), "total_completion_tokens": sum(toks), "mean_completion_tokens": round(sum(toks) / max(1, len(toks)), 1)}
    print(eng.format_score_line(f"{panel_name}/{tag}[raw]", s_raw), f"mean_tok={usage['mean_completion_tokens']}", flush=True)
    if s_raw["overall"]["invalid"] > 0:
        print(eng.format_score_line(f"{panel_name}/{tag}[bf]", s_bf), flush=True)
    out = {"tag": tag, "panel": panel_name, "mode": mode, "spec": spec, "usage": usage, "raw": s_raw, "bf": s_bf}
    publish(eng.RES_REP / "runs" / panel_name / f"{tag}.json", encoded(out))
    return out


def exp2_expanded_baselines(devices):
    print("\n================ EXP 2: BASELINE ON EXPANDED EXTERNAL DEV (anli_r3_dev + folio) ================", flush=True)
    spec = dict(budget=3072, thinking=True, reasoning_effort="xhigh", force_close_think=True, probe_logprobs=True, batch=64, block_size=41)
    res = {}
    for pname in ("anli_r3_dev", "folio"):
        res[pname] = run_config_on_panel("ordinary-xhigh-3072", pname, "ordinary", spec, devices)
    return res


def exp3_prompt_and_effort_ablations(devices):
    print("\n================ EXP 3: EFFORT & PROMPT ABLATIONS (pilot + public + folio) ================", flush=True)
    configs = [
        ("cot_concise-nothink-512", "cot_concise", dict(budget=512, thinking=False, probe_logprobs=True, batch=24, block_size=41)),
        ("ordinary-low-1536", "ordinary", dict(budget=1536, thinking=True, reasoning_effort="low", force_close_think=True, probe_logprobs=True, batch=24, block_size=41)),
        ("ordinary-med-2048", "ordinary", dict(budget=2048, thinking=True, reasoning_effort="medium", force_close_think=True, probe_logprobs=True, batch=24, block_size=41)),
        ("audit-med-2048", "audit", dict(budget=2048, thinking=True, reasoning_effort="medium", force_close_think=True, probe_logprobs=True, batch=24, block_size=41)),
        ("balanced-med-2048", "balanced", dict(budget=2048, thinking=True, reasoning_effort="medium", force_close_think=True, probe_logprobs=True, batch=24, block_size=41)),
        ("biverify-med-2048", "bi_verify", dict(budget=2048, thinking=True, reasoning_effort="medium", force_close_think=True, probe_logprobs=True, batch=24, block_size=41)),
    ]
    panels = ("pilot", "public", "folio")
    summary = {}
    for tag, mode, spec in configs:
        summary[tag] = {}
        for pname in panels:
            summary[tag][pname] = run_config_on_panel(tag, pname, mode, spec, devices)
    publish(eng.RES_REP / "exp3_ablations_summary.json", encoded(summary))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--stage", choices=["exp1", "exp2", "exp3", "all"], default="all")
    a = p.parse_args()
    t0 = time.monotonic()
    if a.stage in ("exp1", "all"):
        exp1_budget_forcing_sealed(a.devices)
    if a.stage in ("exp2", "all"):
        exp2_expanded_baselines(a.devices)
    if a.stage in ("exp3", "all"):
        exp3_prompt_and_effort_ablations(a.devices)
    print(f"\nFinished stage={a.stage} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
