"""Formal Protocol-Compliant Acceptance Runner for Attempt 004 (BFGV-v2).

Follows results/generalization/PROTOCOL.md strictly:
1. Registers & freezes exact code, prompt, model, and development-evidence SHA-256s
   in results/generalization/attempt-004/freeze.json BEFORE blind execution.
2. Runs frozen BFGV-v2 (Stage 1: epistemic_v4-med-3072 [bf] -> Stage 2: closed-taxonomy
   F1-F5/POLARITY xhigh-2560 [stop_only]) on blind 4,407 target items, seals answers.jsonl
   & seal.json, verifies frozen code unchanged, and scores via assess.project_score.
3. ONLY if both overall (4,407) and holdout (1,201) pass (>=90% acc, >=0.88 macro F1),
   unlocks the next unused independent external batch (external2, 669 items), runs BOTH
   exact baseline (ordinary-xhigh-3072 [raw]) and frozen BFGV-v2, seals both, and scores
   via assess.external_score. Leaves external3 completely untouched.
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
from assess import answers, external_score, project_score, seal
import bfgv_v2 as b2
import engine as eng
from final_eval import encoded, publish
import phase3_methods as p3
import prompts as pr
from study import INVALID, OLD, OUT, REPORT, index, lines, read, sha

MODEL_MANIFEST_SHA256 = "9956bbc4593869ca74d607bfcd31335760aa1950cb6f297f33ea3f0b1537f096"

ATTEMPT = 4
ATTEMPT_KEY = f"attempt-{ATTEMPT:03d}"

STAGE1_MODE = "epistemic_v4"
STAGE1_TAG = "epistemic_v4-med-3072"
STAGE1_SPEC = dict(
    budget=3072,
    thinking=True,
    reasoning_effort="medium",
    force_close_think=True,
    probe_logprobs=True,
    batch=24,
)

STAGE2_EFFORT = "xhigh"
STAGE2_BUDGET = 2560
STAGE2_SPEC = dict(
    budget=STAGE2_BUDGET,
    thinking=True,
    reasoning_effort=STAGE2_EFFORT,
    force_close_think=False,
    probe_logprobs=False,
    batch=24,
)

BASELINE_SPEC = dict(
    budget=3072,
    thinking=True,
    reasoning_effort="xhigh",
    force_close_think=False,
    probe_logprobs=False,
    batch=24,
)


def code_hashes():
    files = [
        ROOT / "scripts/research/engine.py",
        ROOT / "scripts/research/worker.py",
        ROOT / "scripts/research/prompts.py",
        ROOT / "scripts/research/phase3_methods.py",
        ROOT / "scripts/research/bfgv_v2.py",
        ROOT / "scripts/research/run_attempt004.py",
        ROOT / "scripts/generalization/study.py",
        ROOT / "scripts/generalization/assess.py",
        ROOT / "scripts/general_nli/resident_judge.py",
        ROOT / "scripts/general_nli/resident.py",
        ROOT / "scripts/general_nli/ssh_transport.py",
        ROOT / "scripts/general_nli/ssh_judge.py",
        ROOT / "scripts/general_nli/budgeted_judge.py",
        ROOT / "scripts/general_nli/context_budget.py",
        ROOT / "scripts/general_nli/final_eval.py",
        ROOT / "src/ab_factcheck/common.py",
        ROOT / "src/ab_factcheck/metrics.py",
    ]
    return {str(p.relative_to(ROOT).as_posix()): sha(p.read_bytes()) for p in files}


def prompt_hashes():
    return {
        "stage1_mode": STAGE1_MODE,
        "stage1_system_sha256": sha(pr.build_messages(STAGE1_MODE, "", "")[0]["content"].encode("utf-8")),
        "stage2_system_sha256": sha(pr.BFGV_V2_SOUNDNESS_SYSTEM.encode("utf-8")),
        "baseline_system_sha256": sha(pr.build_messages("ordinary", "", "")[0]["content"].encode("utf-8")),
    }


def scan_blind(path, expected_sha):
    if sha(path.read_bytes()) != expected_sha:
        raise ValueError(f"Blind input SHA-256 mismatch: {path}")
    rows = index(lines(path))
    if any(set(r) != {"id", "claim", "evidence"} for r in rows.values()):
        raise ValueError(f"Non-blind fields found in {path}")
    return rows


def load_verified_dev_cache(rows, panels=("pilot", "dev", "train_diag")):
    """Reuse verified Stage 1 + Stage 2 records from identical frozen dev runs on matching items."""
    cached_s1_preds = {}
    cached_s1_args = {}
    cached_s1_toks = {}
    cached_s2_preds = {}
    cached_s2_codes = {}
    cached_s2_toks = {}

    for pn in panels:
        p_inp, _ = eng.load_panel(pn)
        s1_dir = eng.RES_OUT / "runs" / pn / STAGE1_TAG
        s2_dir = eng.RES_OUT / "runs" / pn / f"bfgv_v2-{STAGE2_EFFORT}-{STAGE2_BUDGET}-{STAGE1_TAG}"
        if not (s1_dir / "records.jsonl").exists() or not (s2_dir / "records.jsonl").exists():
            continue
        s1_spec = read(s1_dir / "spec.json")["spec"]
        s2_spec = read(s2_dir / "spec.json")["spec"]
        for k, v in STAGE1_SPEC.items():
            if k != "batch" and s1_spec.get(k) != v:
                raise ValueError(f"Dev cache Stage 1 spec mismatch on {pn}: {k}")
        for k, v in STAGE2_SPEC.items():
            if k != "batch" and s2_spec.get(k) != v:
                raise ValueError(f"Dev cache Stage 2 spec mismatch on {pn}: {k}")

        s1_recs = eng.index(lines(s1_dir / "records.jsonl"))
        s1_rout = read(s1_dir / "routing.json")
        s1_preds = eng.predictions_from_records(s1_recs, s1_rout, use_forced=True)

        s2_recs = eng.index(lines(s2_dir / "records.jsonl"))
        s2_rout = read(s2_dir / "routing.json")

        for k, item in p_inp.items():
            if k not in rows or rows[k] != item:
                continue
            if k in cached_s1_preds:
                continue
            cached_s1_preds[k] = s1_preds[k]
            wids1 = s1_rout[k]
            cached_s1_args[k] = p3.extract_argument(s1_recs[wids1[0]], max_chars=500) if wids1 else ""
            cached_s1_toks[k] = sum(s1_recs[w].get("completion_tokens", 0) for w in wids1)
            if s1_preds[k] in ("SUPPORTS", "REFUTES") and k in s2_rout and len(s2_rout[k]) == 1:
                rec2 = s2_recs[s2_rout[k][0]]
                lbl2, code2, _ = b2.parse_bfgv_v2_record(rec2, s1_preds[k])
                cached_s2_preds[k] = lbl2
                cached_s2_codes[k] = code2
                cached_s2_toks[k] = rec2.get("completion_tokens", 0)
            elif s1_preds[k] == "NOT ENOUGH INFO":
                cached_s2_preds[k] = "NOT ENOUGH INFO"
                cached_s2_codes[k] = "SKIPPED_NEI"
                cached_s2_toks[k] = 0

    return cached_s1_preds, cached_s1_args, cached_s1_toks, cached_s2_preds, cached_s2_codes, cached_s2_toks


def run_bfgv_v2_blind(rows, devices, work_dir, *, use_dev_cache=False):
    """Run frozen BFGV-v2 on arbitrary blind {id: {id, claim, evidence}} dict."""
    s1_preds, s1_args, s1_toks = {}, {}, {}
    final_preds, codes, s2_toks = {}, {}, {}

    if use_dev_cache:
        s1_preds, s1_args, s1_toks, final_preds, codes, s2_toks = load_verified_dev_cache(rows)
        print(f"[BFGV-v2] Verified dev cache hits: {len(s1_preds)}/{len(rows)}", flush=True)

    # Stage 1 on uncached items
    todo_s1 = [rows[k] for k in sorted(rows) if k not in s1_preds]
    if todo_s1:
        print(f"[BFGV-v2] Stage 1 ({STAGE1_TAG}) running on {len(todo_s1)} items...", flush=True)
        bs1 = min(64, max(1, math.ceil(len(todo_s1) / (len(devices) * 4))))
        recs1, rout1 = eng.run_chat_job(
            todo_s1,
            lambda c, e: pr.build_messages(STAGE1_MODE, c, e),
            STAGE1_SPEC,
            devices,
            work_dir / "stage1",
            block_size=bs1,
        )
        p1_new = eng.predictions_from_records(recs1, rout1, use_forced=True)
        for k in p1_new:
            s1_preds[k] = p1_new[k]
            wids = rout1[k]
            s1_args[k] = p3.extract_argument(recs1[wids[0]], max_chars=500) if wids else ""
            s1_toks[k] = sum(recs1[w].get("completion_tokens", 0) for w in wids)

    # Stage 2 on S/R items not already cached
    todo_s2_ids = sorted(k for k in rows if k not in final_preds and s1_preds[k] in ("SUPPORTS", "REFUTES"))
    for k in rows:
        if k not in final_preds and s1_preds[k] not in ("SUPPORTS", "REFUTES"):
            final_preds[k] = s1_preds[k]
            codes[k] = "SKIPPED_NEI"
            s2_toks[k] = 0

    if todo_s2_ids:
        print(f"[BFGV-v2] Stage 2 (bfgv_v2-{STAGE2_EFFORT}-{STAGE2_BUDGET}) running on {len(todo_s2_ids)} S/R items...", flush=True)
        sub_rows = [rows[k] for k in todo_s2_ids]
        ce_to_k = {(rows[k]["claim"], rows[k]["evidence"]): k for k in todo_s2_ids}

        def build_s2(c, e):
            k = ce_to_k.get((c, e))
            if k is None:
                for ck in todo_s2_ids:
                    if rows[ck]["claim"] == c:
                        k = ck
                        break
            return pr.build_bfgv_v2_messages(c, e, s1_preds[k], s1_args[k])

        bs2 = min(64, max(1, math.ceil(len(sub_rows) / (len(devices) * 4))))
        recs2, rout2 = eng.run_chat_job(
            sub_rows,
            build_s2,
            STAGE2_SPEC,
            devices,
            work_dir / "stage2",
            block_size=bs2,
        )
        for k in todo_s2_ids:
            wids = rout2.get(k, [])
            if len(wids) != 1:
                final_preds[k] = s1_preds[k]
                codes[k] = "MULTI_WINDOW_RETAINED"
                s2_toks[k] = sum(recs2[w].get("completion_tokens", 0) for w in wids)
                continue
            rec2 = recs2[wids[0]]
            lbl2, code2, _ = b2.parse_bfgv_v2_record(rec2, s1_preds[k])
            final_preds[k] = lbl2
            codes[k] = code2
            s2_toks[k] = rec2.get("completion_tokens", 0)

    if set(final_preds) != set(rows):
        raise ValueError("Incomplete final predictions")

    n = len(rows)
    changed = sum(final_preds[k] != s1_preds[k] for k in rows)
    usage = {
        "n": n,
        "stage1_mean_tokens": sum(s1_toks.values()) / n,
        "stage2_mean_tokens": sum(s2_toks.values()) / n,
        "total_mean_tokens": (sum(s1_toks.values()) + sum(s2_toks.values())) / n,
        "stage2_audited": sum(1 for k in rows if s1_preds[k] in ("SUPPORTS", "REFUTES")),
        "stage2_changed": changed,
        "fallacy_codes": dict(Counter(codes.values())),
        "stage1_invalids": sum(1 for v in s1_preds.values() if v == INVALID),
        "final_invalids": sum(1 for v in final_preds.values() if v == INVALID),
    }
    publish(work_dir / "usage_summary.json", encoded(usage))
    return final_preds, usage


def run_baseline_blind(rows, devices, work_dir):
    """Run exact frozen baseline (ordinary-xhigh-3072, raw without budget forcing) on blind items."""
    ordered = [rows[k] for k in sorted(rows)]
    bs = min(48, max(1, math.ceil(len(ordered) / (len(devices) * 3))))
    recs, rout = eng.run_chat_job(
        ordered,
        lambda c, e: pr.build_messages("ordinary", c, e),
        BASELINE_SPEC,
        devices,
        work_dir / "raw_run",
        block_size=bs,
    )
    preds = eng.predictions_from_records(recs, rout, use_forced=False)
    usage = {
        "n": len(rows),
        "mean_tokens": sum(r.get("completion_tokens", 0) for r in recs.values()) / len(rows),
        "invalids": sum(1 for v in preds.values() if v == INVALID),
    }
    publish(work_dir / "usage_summary.json", encoded(usage))
    return preds, usage


def freeze_attempt():
    report = REPORT / ATTEMPT_KEY
    for i in range(1, ATTEMPT):
        if read(REPORT / f"attempt-{i:03d}" / "outcome.json")["pass"]:
            raise ValueError(f"Attempt {i} already passed")

    previous = read(OLD / "prediction_seal.json")
    model = read(REPORT / "base_model_verification.json")
    if model["record_sha256"] != MODEL_MANIFEST_SHA256 or sha((OLD / "predictions.jsonl").read_bytes()) != previous["sha256"]:
        raise ValueError("Model manifest or sealed baseline mismatch")

    dev_ev_paths = [
        REPORT / "PROTOCOL.md",
        REPORT / "external.json",
        REPORT / "baseline.json",
        OLD / "blind_input.json",
        OLD / "prediction_seal.json",
        eng.RES_REP / "runs/pilot" / f"bfgv_v2-{STAGE2_EFFORT}-{STAGE2_BUDGET}-{STAGE1_TAG}.json",
        eng.RES_REP / "runs/public" / f"bfgv_v2-{STAGE2_EFFORT}-{STAGE2_BUDGET}-{STAGE1_TAG}.json",
        eng.RES_REP / "runs/anli_r3_dev" / f"bfgv_v2-{STAGE2_EFFORT}-{STAGE2_BUDGET}-{STAGE1_TAG}.json",
        eng.RES_REP / "runs/folio" / f"bfgv_v2-{STAGE2_EFFORT}-{STAGE2_BUDGET}-{STAGE1_TAG}.json",
        eng.RES_REP / f"full_dev_bfgv_v2-{STAGE1_TAG}-{STAGE2_EFFORT}-{STAGE2_BUDGET}.json",
    ]
    missing = [str(p) for p in dev_ev_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing dev evidence before freeze: {missing}")

    identity = {
        "attempt": ATTEMPT,
        "method_name": "BFGV-v2 (Medium Balanced Stage-1 + Closed-Taxonomy F1-F5/POLARITY Stop-Only Auditor)",
        "model": MODEL_MANIFEST_SHA256,
        "baseline_seal_sha256": previous["sha256"],
        "stage1": {"mode": STAGE1_MODE, "spec": STAGE1_SPEC},
        "stage2": {"name": "bfgv_v2_closed_taxonomy_stop_only", "spec": STAGE2_SPEC},
        "prompts": prompt_hashes(),
        "code": code_hashes(),
        "evidence": {str(p.relative_to(ROOT).as_posix()): sha(p.read_bytes()) for p in dev_ev_paths},
    }
    freeze_path = report / "freeze.json"
    if freeze_path.exists():
        existing = read(freeze_path)
        if existing != identity:
            raise ValueError("Attempt 004 freeze.json already exists with different identity")
        return existing
    publish(freeze_path, encoded(identity))
    return identity


def verify_freeze(identity):
    if code_hashes() != identity["code"]:
        raise ValueError("Code changed after freeze!")
    if prompt_hashes() != identity["prompts"]:
        raise ValueError("Prompts changed after freeze!")
    for rel, expected in identity["evidence"].items():
        if sha((ROOT / rel).read_bytes()) != expected:
            raise ValueError(f"Evidence file changed after freeze: {rel}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[0, 2, 3, 4, 5])
    p.add_argument("--freeze-only", action="store_true")
    a = p.parse_args()
    t0 = time.monotonic()

    report = REPORT / ATTEMPT_KEY
    if (report / "outcome.json").exists():
        print("Attempt 004 already completed:", read(report / "outcome.json"))
        return

    identity = freeze_attempt()
    verify_freeze(identity)
    print(f"[Attempt 004] Frozen & verified -> {report / 'freeze.json'}", flush=True)
    if a.freeze_only:
        return

    # 1. Blind 4,407 target dataset
    proj_dir = OUT / ATTEMPT_KEY / "project"
    if not (proj_dir / "seal.json").exists():
        blind_path = ROOT / "outputs/general_nli/final/input.jsonl"
        blind_sha = read(OLD / "blind_input.json")["sha256"]
        rows = scan_blind(blind_path, blind_sha)
        if len(rows) != 4407:
            raise ValueError(f"Expected 4407 items, got {len(rows)}")
        preds, proj_usage = run_bfgv_v2_blind(rows, a.devices, proj_dir / "work", use_dev_cache=True)
        seal(proj_dir, preds, rows)
        publish(report / "project_usage.json", encoded(proj_usage))
        print(f"[Attempt 004] Sealed 4,407 predictions. Usage: {proj_usage}", flush=True)

    verify_freeze(identity)
    proj_scores = project_score(proj_dir)
    publish(report / "project.json", encoded(proj_scores))
    print(
        f"[Attempt 004] PROJECT: overall={proj_scores['overall']['correct']}/4407 "
        f"({proj_scores['overall']['accuracy']:.4f}, F1={proj_scores['overall']['macro_f1']:.4f}), "
        f"holdout={proj_scores['holdout']['correct']}/1201 "
        f"({proj_scores['holdout']['accuracy']:.4f}, F1={proj_scores['holdout']['macro_f1']:.4f}), "
        f"r2a={proj_scores['r2a']['accuracy']:.4f}, r2b={proj_scores['r2b']['accuracy']:.4f}, "
        f"pass={proj_scores['pass']}",
        flush=True,
    )

    success = False
    if proj_scores["pass"]:
        prior_slots = sum((REPORT / f"attempt-{i:03d}" / "external-slot.json").exists() for i in range(1, ATTEMPT))
        ext_name = f"external{prior_slots + 1}"
        if ext_name != "external2":
            raise ValueError(f"Expected external2, resolved {ext_name}")
        ext_manifest = read(REPORT / "external.json")["batches"][ext_name]
        publish(report / "external-slot.json", encoded({"name": ext_name, "panel": ext_manifest}))

        ext_rows = scan_blind(OUT / "panels" / ext_name / "input.jsonl", ext_manifest["input"])
        ext_dir = OUT / ATTEMPT_KEY / ext_name

        if not (ext_dir / "baseline" / "seal.json").exists():
            base_preds, base_usage = run_baseline_blind(ext_rows, a.devices, ext_dir / "baseline_work")
            seal(ext_dir / "baseline", base_preds, ext_rows)
            publish(report / "external_baseline_usage.json", encoded(base_usage))
            print(f"[Attempt 004] Sealed {ext_name} baseline. Usage: {base_usage}", flush=True)

        if not (ext_dir / "candidate" / "seal.json").exists():
            cand_preds, cand_usage = run_bfgv_v2_blind(ext_rows, a.devices, ext_dir / "candidate_work", use_dev_cache=False)
            seal(ext_dir / "candidate", cand_preds, ext_rows)
            publish(report / "external_candidate_usage.json", encoded(cand_usage))
            print(f"[Attempt 004] Sealed {ext_name} candidate. Usage: {cand_usage}", flush=True)

        verify_freeze(identity)
        ext_result = external_score(ext_name, ext_dir / "baseline", ext_dir / "candidate")
        publish(report / "external.json", encoded(ext_result))
        success = bool(ext_result["transfer"]["pass"])
        print(f"[Attempt 004] EXTERNAL ({ext_name}) transfer: {ext_result['transfer']}", flush=True)

    publish(report / "outcome.json", encoded({"pass": success, "elapsed_seconds": round(time.monotonic() - t0, 1)}))
    print(f"[Attempt 004] ALL CONDITIONS MET: {success} (elapsed {time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
