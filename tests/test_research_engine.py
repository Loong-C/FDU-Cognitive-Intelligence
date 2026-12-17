"""Offline unit tests for research harness utilities (purely synthetic)."""

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/research")]

import engine as eng
import prompts as pr


def test_probs_from_logprobs_normalized():
    lp = {"SUPPORTS": -0.2, "REFUTES": -1.2, "NOT ENOUGH INFO": -2.2}
    p = eng.probs_from_logprobs(lp)
    assert math.isclose(sum(p.values()), 1.0, rel_tol=1e-9)
    assert p["SUPPORTS"] > p["REFUTES"] > p["NOT ENOUGH INFO"]
    assert eng.probs_from_logprobs({}) is None


def test_extract_label_variants():
    assert eng.extract_label({"text": "A", "finish_reason": "stop"}, choice=True) == "SUPPORTS"
    assert eng.extract_label({"text": "B", "finish_reason": "stop"}, choice=True) == "REFUTES"
    assert eng.extract_label({"text": "C", "finish_reason": "stop"}, choice=True) == "NOT ENOUGH INFO"
    assert eng.extract_label({"text": " SUPPORT", "finish_reason": "length"}, final_choice=True) == "SUPPORTS"
    assert eng.extract_label({"text": " REF", "finish_reason": "length"}, final_choice=True) == "REFUTES"
    assert eng.extract_label({"text": " NOT", "finish_reason": "length"}, final_choice=True) == "NOT ENOUGH INFO"

    rec_trunc = {"text": "still thinking...", "finish_reason": "length", "forced_label": "REFUTES"}
    assert eng.extract_label(rec_trunc, use_forced=False) == "INVALID"
    assert eng.extract_label(rec_trunc, use_forced=True) == "REFUTES"

    rec_ok = {"text": "reason</think>\nOne sentence.\nFINAL: SUPPORTS", "finish_reason": "stop"}
    assert eng.extract_label(rec_ok, use_forced=False) == "SUPPORTS"


def test_prompt_builders_only_take_claim_and_evidence():
    for mode in (
        "ordinary", "audit", "balanced", "bi_verify", "pragmatic", "cot_concise",
        "epistemic_v2", "epistemic_v3", "epistemic_v4", "epistemic_v5", "audit_v2", "audit_v3", "binary_pos", "binary_neg",
    ):
        msgs = pr.build_messages(mode, "A cat sat.", "A cat sat on a mat.")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
        assert "A cat sat." in msgs[1]["content"]
        assert "A cat sat on a mat." in msgs[1]["content"]

    jmsgs = pr.build_judge_messages("C", "E", "SUPPORTS", "reason a", "NOT ENOUGH INFO", "reason b")
    assert len(jmsgs) == 2
    assert "READER A VERDICT: SUPPORTS" in jmsgs[1]["content"]
    assert "READER B VERDICT: NOT ENOUGH INFO" in jmsgs[1]["content"]

    s2a = pr.build_bfgv_soundness_messages("C", "E", "REFUTES", "arg")
    assert len(s2a) == 2 and "FIRST-PASS VERDICT: REFUTES" in s2a[1]["content"]
    s2b = pr.build_bfgv_recovery_messages("C", "E", "gap")
    assert len(s2b) == 2 and "FIRST-PASS CLAIMED GAP: gap" in s2b[1]["content"]
    v2 = pr.build_bfgv_v2_messages("C", "E", "REFUTES", "arg")
    assert len(v2) == 2 and "CLOSED TAXONOMY ONLY" in v2[0]["content"]
    v3 = pr.build_bfgv_v3_messages("C", "E", "SUPPORTS", "arg")
    assert len(v3) == 2 and "closed-world" in v3[0]["content"].lower()


def test_bfgv_v2_parser_and_gating():
    import bfgv_v2 as b2

    # Truncated record always retains stage1
    rec_trunc = {"finish_reason": "length", "text": "thinking..."}
    assert b2.parse_bfgv_v2_record(rec_trunc, "SUPPORTS") == ("SUPPORTS", "TRUNCATED", False)

    # FALLACY: NONE retains stage1 even if FINAL line drifted
    rec_none = {"finish_reason": "stop", "text": "ok</think>\nFALLACY: NONE\nREASON: valid.\nFINAL: NOT ENOUGH INFO"}
    assert b2.parse_bfgv_v2_record(rec_none, "SUPPORTS") == ("SUPPORTS", "NONE", False)

    # Valid F2 overturns REFUTES -> NOT ENOUGH INFO
    rec_f2 = {"finish_reason": "stop", "text": "ok</think>\nFALLACY: F2\nREASON: distinct individual.\nFINAL: NOT ENOUGH INFO"}
    assert b2.parse_bfgv_v2_record(rec_f2, "REFUTES") == ("NOT ENOUGH INFO", "F2", True)

    # Valid POLARITY flips SUPPORTS -> REFUTES
    rec_pol = {"finish_reason": "stop", "text": "ok</think>\nFALLACY: POLARITY\nREASON: reversed.\nFINAL: REFUTES"}
    assert b2.parse_bfgv_v2_record(rec_pol, "SUPPORTS") == ("REFUTES", "POLARITY", True)


def test_attempt004_hashes_pure_and_deterministic():
    import run_attempt004 as a4
    import run_attempt005 as a5

    h1 = a4.code_hashes()
    h2 = a4.code_hashes()
    assert h1 == h2 and len(h1) >= 15
    ph = a4.prompt_hashes()
    assert ph["stage1_mode"] == "epistemic_v4"
    assert len(ph["stage1_system_sha256"]) == 64
    assert len(ph["stage2_system_sha256"]) == 64

    h5 = a5.code_hashes()
    assert h5 == a5.code_hashes() and len(h5) >= 17
    ph5 = a5.prompt_hashes()
    assert ph5["stage1_system_sha256"] == ph["stage1_system_sha256"]
    assert ph5["stage2_system_sha256"] != ph["stage2_system_sha256"]


def test_polarity_dual_involution_and_isolation():
    import polarity_dual as pdv

    for lbl in ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO"):
        assert pdv.FLIP[pdv.FLIP[lbl]] == lbl
    msgs = pdv.build_negator_messages("Alice won the race.")
    assert len(msgs) == 2
    assert "Alice won the race." in msgs[1]["content"]
    dmsgs = pdv.build_dual_judge_messages("C", "not C", "E", "REFUTES", "a1", "NOT ENOUGH INFO", "a2")
    assert "ORIGINAL CLAIM (C):" in dmsgs[1]["content"]
    assert "NEGATED CLAIM (not-C):" in dmsgs[1]["content"]


def test_adaptive_sc_and_lazy_3vote():
    import adaptive_sc as asc

    # Unanimous first 3 -> stops at 3 samples
    s_unanimous = [
        {"text": "ok</think>\nFINAL: SUPPORTS", "finish_reason": "stop", "completion_tokens": 100},
        {"text": "ok</think>\nFINAL: SUPPORTS", "finish_reason": "stop", "completion_tokens": 120},
        {"text": "ok</think>\nFINAL: SUPPORTS", "finish_reason": "stop", "completion_tokens": 110},
        {"text": "ok</think>\nFINAL: REFUTES", "finish_reason": "stop", "completion_tokens": 200},
        {"text": "ok</think>\nFINAL: REFUTES", "finish_reason": "stop", "completion_tokens": 200},
    ]
    lbl, calls, toks = asc.adaptive_sc_predict(s_unanimous, initial_k=3, max_k=5)
    assert lbl == "SUPPORTS" and calls == 3 and toks == 330

    # Split first 3 -> escalates to 5 samples and flips to REFUTES (3 vs 2)
    s_split = [
        {"text": "ok</think>\nFINAL: SUPPORTS", "finish_reason": "stop", "completion_tokens": 100},
        {"text": "ok</think>\nFINAL: SUPPORTS", "finish_reason": "stop", "completion_tokens": 100},
        {"text": "ok</think>\nFINAL: REFUTES", "finish_reason": "stop", "completion_tokens": 100},
        {"text": "ok</think>\nFINAL: REFUTES", "finish_reason": "stop", "completion_tokens": 100},
        {"text": "ok</think>\nFINAL: REFUTES", "finish_reason": "stop", "completion_tokens": 100},
    ]
    lbl2, calls2, toks2 = asc.adaptive_sc_predict(s_split, initial_k=3, max_k=5)
    assert lbl2 == "REFUTES" and calls2 == 5 and toks2 == 500

    # Lazy 3-vote mathematical identity with full 3-vote
    pa = {"1": "SUPPORTS", "2": "SUPPORTS", "3": "SUPPORTS"}
    pb = {"1": "SUPPORTS", "2": "REFUTES", "3": "REFUTES"}
    pc = {"2": "REFUTES", "3": "NOT ENOUGH INFO"}  # item 1 never needs C
    out, ties = asc.lazy_3vote_combine(pa, pb, pc, tie_break="a")
    assert out == {"1": "SUPPORTS", "2": "REFUTES", "3": "SUPPORTS"}
    assert ties == 1
