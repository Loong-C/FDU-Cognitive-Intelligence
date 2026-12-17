"""Synthetic checks for the second independent verification procedure."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import adaptive_review as adaptive
from policy import apply, NEUTRAL
from study import INVALID


def test_evidence_length_cap():
    assert adaptive.limit(0, 4) == 512
    assert adaptive.limit(50, 4) == 712
    assert adaptive.limit(256, 4) == adaptive.limit(2048, 4) == 1536
    with pytest.raises(ValueError):
        adaptive.limit(60, 0)


def test_both_requires_valid_completed_review():
    base = {"a":"SUPPORTS", "b":"REFUTES", "c":"SUPPORTS", "d":"REFUTES",
            "e":INVALID, "f":NEUTRAL, "g":"REFUTES"}
    evidence = {k:50 for k in base}
    raw = {"a":(NEUTRAL,712), "b":(NEUTRAL,713), "c":(INVALID,19),
           "d":("SUPPORTS",80), "g":(NEUTRAL,80)}
    decision = adaptive.checked_review(raw, evidence, 4)
    result = apply(base, {"e":"REFUTES"}, decision, "both")
    assert result == dict(base,a=NEUTRAL,e="REFUTES",g=NEUTRAL)


def test_mismatched_sealed_review_is_rejected():
    with pytest.raises(ValueError):
        adaptive.check_labels({"a":(NEUTRAL,18)}, {"a":"REFUTES"})
    with pytest.raises(ValueError):
        adaptive.check_labels({"a":(NEUTRAL,18)}, {})


def test_public_floor_and_dev_gate():
    def public(f):
        return {k:{"macro_f1":f} for k in ("anli","control","wanli")}
    def local(n):
        return {"overall":{"n":100, "correct":n, "accuracy":n/100, "macro_f1":.90}}
    p = {"baseline":public(.80), "candidates":{"1":public(.80), "2":public(.79),
                                             "3":public(.77), "4":public(.79)}}
    d = {"candidates":{"1":local(89), "2":local(92), "3":local(100), "4":local(92)}}
    assert adaptive.select(d,p) == 2
    d["candidates"]["2"] = d["candidates"]["4"] = local(89)
    with pytest.raises(ValueError):
        adaptive.select(d,p)
