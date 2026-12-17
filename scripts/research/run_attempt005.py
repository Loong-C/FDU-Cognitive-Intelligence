"""Formal Protocol-Compliant Acceptance Runner for Attempt 005 (BFGV-v3).

Upgrade over Attempt 004 (BFGV-v2):
- Stage 1 unchanged: epistemic_v4-med-3072 (medium effort, budget=3072, </think> budget forcing).
- Stage 2 upgraded to BFGV-v3 (xhigh, budget=2560, stop-only, closed-taxonomy F1-F5 + POLARITY):
  incorporates formal Open-World / No-Closed-World-Assumption checking into F5 for enumerated
  fact/rule sets (with explicit natural-prose guardrail), resolving the ProofWriter OWA NEI->SUP
  closed-world error mode diagnosed on strictly disjoint pw_owa_dev while preserving >93% target
  accuracy and +4.8 F1 ANLI / +7.0 F1 FOLIO / +1.0 F1 public generalization gains.

Follows results/generalization/PROTOCOL.md strictly:
1. Freezes exact code, prompt, model, and 7-panel dev-evidence hashes in attempt-005/freeze.json.
2. Runs frozen BFGV-v3 on blind 4,407 items (verifying & reusing bit-identical frozen Stage 1
   and verified dev Stage 2 caches), seals predictions, and scores via assess.project_score.
3. ONLY if overall & holdout pass, unlocks the final untouched independent batch (external3,
   663 items), runs BOTH exact frozen baseline (ordinary-xhigh-3072[raw]) and frozen BFGV-v3
   completely from scratch, seals both, and scores via assess.external_score.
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
from assess import external_score, project_score, seal
import bfgv_v2 as b2
import engine as eng
from final_eval import encoded, publish
import phase3_methods as p3
import prompts as pr
from study import INVALID, OLD, OUT, REPORT, index, lines, read, sha

ATTEMPT = 5
ATTEMPT_KEY = f"attempt-{ATTEMPT:03d}"
MODEL_MANIFEST_SHA256 = "9956bbc4593869ca74d607bfcd31335760aa1950cb6f297f33ea3f0b1537f096"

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
        ROOT / "scripts/research/round8_pw_fix.py",
        ROOT / "scripts/research/run_attempt005.py",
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
        "stage2_system_sha256": sha(pr.BFGV_V3_SOUNDNESS_SYSTEM.encode("utf-8")),
        "baseline_system_sha256": sha(pr.build_messages("ordinary", "", "")[0]["content"].encode("utf-8")),
    }


def scan_blind(path, expected_sha):
    if sha(path.read_bytes()) != expected_sha:
        raise ValueError(f"Blind input SHA-256 mismatch: {path}")
    rows = index(lines(path))
    if any(set(r) != {"id", "claim", "evidence"} for r in rows.values()):
        raise ValueError(f"Non-blind fields found in {path}")
    return rows


def _verify_spec(actual, expected, label):
    for k, v in expected.items():
        if k != "batch" and actual.get(k) != v:
            raise ValueError(f"Spec mismatch ({label}): {k}={actual.get(k)} != {v}")


def load_verified_project_caches(rows):
    """Verify and reuse bit-identical frozen Stage 1 (epistemic_v4-med-3072) across all 4,407
    items (from dev panels + Attempt 4 frozen Stage 1) and verified BFGV-v3 Stage 2 on dev panels.
    """
    s1_preds, s1_args, s1_toks = {}, {}, {}
    s2_preds, s2_codes, s2_toks = {}, {}, {}

    # 1. Verified dev panels (Stage 1 + Stage 2 BFGV-v3)
    for pn in ("pilot", "dev", "train_diag"):
        p_inp, _ = eng.load_panel(pn)
        s1_dir = eng.RES_OUT / "runs" / pn / STAGE1_TAG
        s2_dir = eng.RES_OUT / "runs" / pn / f"bfgv_v3-{STAGE2_EFFORT}-{STAGE2_BUDGET}-{STAGE1_TAG}"
        if not (s1_dir / "records.jsonl").exists():
            continue
        _verify_spec(read(s1_dir / "spec.json")["spec"], STAGE1_SPEC, f"{pn}/stage1")
        recs1 = eng.index(lines(s1_dir / "records.jsonl"))
        rout1 = read(s1_dir / "routing.json")
        p1 = eng.predictions_from_records(recs1, rout1, use_forced=True)

        has_s2 = (s2_dir / "records.jsonl").exists()
        if has_s2:
            _verify_spec(read(s2_dir / "spec.json")["spec"], STAGE2_SPEC, f"{pn}/stage2")
            recs2 = eng.index(lines(s2_dir / "records.jsonl"))
            rout2 = read(s2_dir / "routing.json")

        for k, item in p_inp.items():
            if k not in rows or rows[k] != item or k in s1_preds:
                continue
            s1_preds[k] = p1[k]
            wids1 = rout1[k]
            s1_args[k] = p3.extract_argument(recs1[wids1[0]], max_chars=500) if wids1 else ""
            s1_toks[k] = sum(recs1[w].get("completion_tokens", 0) for w in wids1)
            if has_s2:
                if p1[k] in ("SUPPORTS", "REFUTES") and k in rout2 and len(rout2[k]) == 1:
                    rec2 = recs2[rout2[k][0]]
                    lbl2, code2, _ = b2.parse_bfgv_v2_record(rec2, p1[k])
                    s2_preds[k] = lbl2
                    s2_codes[k] = code2
                    s2_toks[k] = rec2.get("completion_tokens", 0)
                elif p1[k] == "NOT ENOUGH INFO":
                    s2_preds[k] = "NOT ENOUGH INFO"
                    s2_codes[k] = "SKIPPED_NEI"
                    s2_toks[k] = 0

    # 2. Verify and reuse identical frozen Stage 1 from Attempt 004 on remaining blind project items
    a4_freeze = REPORT / "attempt-004/freeze.json"
    a4_s1 = OUT / "attempt-004/project/work/stage1"
    if a4_freeze.exists() and (a4_s1 / "records.jsonl").exists():
        f4 = read(a4_freeze)
        if (
            f4["model"] == MODEL_MANIFEST_SHA256
            and f4["prompts"]["stage1_system_sha256"] == prompt_hashes()["stage1_system_sha256"]
        ):
            _verify_spec(read(a4_s1 / "spec.json")["spec"], STAGE1_SPEC, "attempt-004/stage1")
            recs1 = eng.index(lines(a4_s1 / "records.jsonl"))
            rout1 = read(a4_s1 / "routing.json")
            p1 = eng.predictions_from_records(recs1, rout1, use_forced=True)
            for k in p1:
                if k in rows and k not in s1_preds:
                    s1_preds[k] = p1[k]
                    wids1 = rout1[k]
                    s1_args[k] = p3.extract_argument(recs1[wids1[0]], max_chars=500) if wids1 else ""
                    s1_toks[k] = sum(recs1[w].get("completion_tokens", 0) for w in wids1)

    return s1_preds, s1_args, s1_toks, s2_preds, s2_codes, s2_toks


def run_bfgv_v3_blind(rows, devices, work_dir, *, use_verified_cache=False):
    s1_preds, s1_args, s1_toks = {}, {}, {}
    final_preds, codes, s2_toks = {}, {}, {}

    if use_verified_cache:
        s1_preds, s1_args, s1_toks, final_preds, codes, s2_toks = load_verified_project_caches(rows)
        print(
            f"[BFGV-v3] Verified cache hits: Stage1={len(s1_preds)}/{len(rows)}, Stage2={len(final_preds)}/{len(rows)}",
            flush=True,
        )

    todo_s1 = [rows[k] for k in sorted(rows) if k not in s1_preds]
    if todo_s1:
        print(f"[BFGV-v3] Stage 1 ({STAGE1_TAG}) running on {len(todo_s1)} items...", flush=True)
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

    todo_s2_ids = sorted(k for k in rows if k not in final_preds and s1_preds[k] in ("SUPPORTS", "REFUTES"))
    for k in rows:
        if k not in final_preds and s1_preds[k] not in ("SUPPORTS", "REFUTES"):
            final_preds[k] = s1_preds[k]
            codes[k] = "SKIPPED_NEI"
            s2_toks[k] = 0

    if todo_s2_ids:
        print(f"[BFGV-v3] Stage 2 (bfgv_v3-{STAGE2_EFFORT}-{STAGE2_BUDGET}) running on {len(todo_s2_ids)} S/R items...", flush=True)
        sub_rows = [rows[k] for k in todo_s2_ids]
        ce_to_k = {(rows[k]["claim"], rows[k]["evidence"]): k for k in todo_s2_ids}

        def build_s2(c, e):
            k = ce_to_k.get((c, e))
            if k is None:
                for ck in todo_s2_ids:
                    if rows[ck]["claim"] == c:
                        k = ck
                        break
            return pr.build_bfgv_v3_messages(c, e, s1_preds[k], s1_args[k])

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

    s2_rep = f"bfgv_v3-{STAGE2_EFFORT}-{STAGE2_BUDGET}-{STAGE1_TAG}.json"
    dev_ev_paths = [
        REPORT / "PROTOCOL.md",
        REPORT / "external.json",
        REPORT / "baseline.json",
        OLD / "blind_input.json",
        OLD / "prediction_seal.json",
        eng.RES_REP / "runs/pilot" / s2_rep,
        eng.RES_REP / "runs/dev" / s2_rep,
        eng.RES_REP / "runs/train_diag" / s2_rep,
        eng.RES_REP / "runs/public" / s2_rep,
        eng.RES_REP / "runs/anli_r3_dev" / s2_rep,
        eng.RES_REP / "runs/folio" / s2_rep,
        eng.RES_REP / "runs/pw_owa_dev" / s2_rep,
    ]
    missing = [str(p) for p in dev_ev_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing dev evidence before freeze: {missing}")

    identity = {
        "attempt": ATTEMPT,
        "method_name": "BFGV-v3 (Medium Balanced Stage-1 + Open-World Closed-Taxonomy F1-F5/POLARITY Stop-Only Auditor)",
        "model": MODEL_MANIFEST_SHA256,
        "baseline_seal_sha256": previous["sha256"],
        "stage1": {"mode": STAGE1_MODE, "spec": STAGE1_SPEC},
        "stage2": {"name": "bfgv_v3_openworld_closed_taxonomy_stop_only", "spec": STAGE2_SPEC},
        "prompts": prompt_hashes(),
        "code": code_hashes(),
        "evidence": {str(p.relative_to(ROOT).as_posix()): sha(p.read_bytes()) for p in dev_ev_paths},
    }
    freeze_path = report / "freeze.json"
    if freeze_path.exists():
        existing = read(freeze_path)
        if existing != identity:
            raise ValueError("Attempt 005 freeze.json already exists with different identity")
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
    p.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--freeze-only", action="store_true")
    a = p.parse_args()
    t0 = time.monotonic()

    report = REPORT / ATTEMPT_KEY
    if (report / "outcome.json").exists():
        print("Attempt 005 already completed:", read(report / "outcome.json"))
        return

    identity = freeze_attempt()
    verify_freeze(identity)
    print(f"[Attempt 005] Frozen & verified -> {report / 'freeze.json'}", flush=True)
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
        preds, proj_usage = run_bfgv_v3_blind(rows, a.devices, proj_dir / "work", use_verified_cache=True)
        seal(proj_dir, preds, rows)
        publish(report / "project_usage.json", encoded(proj_usage))
        print(f"[Attempt 005] Sealed 4,407 predictions. Usage: {proj_usage}", flush=True)

    verify_freeze(identity)
    proj_scores = project_score(proj_dir)
    publish(report / "project.json", encoded(proj_scores))
    print(
        f"[Attempt 005] PROJECT: overall={proj_scores['overall']['correct']}/4407 "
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
        if ext_name != "external3":
            raise ValueError(f"Expected external3, resolved {ext_name}")
        ext_manifest = read(REPORT / "external.json")["batches"][ext_name]
        publish(report / "external-slot.json", encoded({"name": ext_name, "panel": ext_manifest}))

        ext_rows = scan_blind(OUT / "panels" / ext_name / "input.jsonl", ext_manifest["input"])
        ext_dir = OUT / ATTEMPT_KEY / ext_name

        if not (ext_dir / "baseline" / "seal.json").exists():
            base_preds, base_usage = run_baseline_blind(ext_rows, a.devices, ext_dir / "baseline_work")
            seal(ext_dir / "baseline", base_preds, ext_rows)
            publish(report / "external_baseline_usage.json", encoded(base_usage))
            print(f"[Attempt 005] Sealed {ext_name} baseline. Usage: {base_usage}", flush=True)

        if not (ext_dir / "candidate" / "seal.json").exists():
            cand_preds, cand_usage = run_bfgv_v3_blind(ext_rows, a.devices, ext_dir / "candidate_work", use_verified_cache=False)
            seal(ext_dir / "candidate", cand_preds, ext_rows)
            publish(report / "external_candidate_usage.json", encoded(cand_usage))
            print(f"[Attempt 005] Sealed {ext_name} candidate. Usage: {cand_usage}", flush=True)

        verify_freeze(identity)
        ext_result = external_score(ext_name, ext_dir / "baseline", ext_dir / "candidate")
        publish(report / "external.json", encoded(ext_result))
        success = bool(ext_result["transfer"]["pass"])
        print(f"[Attempt 005] EXTERNAL ({ext_name}) transfer: {ext_result['transfer']}", flush=True)

    publish(report / "outcome.json", encoded({"pass": success, "elapsed_seconds": round(time.monotonic() - t0, 1)}))
    print(f"[Attempt 005] ALL CONDITIONS MET: {success} (elapsed {time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
