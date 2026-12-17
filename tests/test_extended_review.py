"""Synthetic checks only. No model, private inputs or network required."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extended_review as e


def test_only_incomplete_review_and_failed_primary_are_eligible():
    base = dict(a="SUPPORTS", b="REFUTES", c=e.NEUTRAL, d=e.INVALID, f="SUPPORTS")
    details = dict(a=(e.INVALID, 1536), b=(e.NEUTRAL, 1200), f=(e.INVALID, 1535))
    sizes = dict.fromkeys(base, 50)
    prior = e.second(base, {"d": e.NEUTRAL}, details, sizes)
    assert prior == dict(base, d=e.NEUTRAL)
    assert e.requests(base, details, "full") == {"a"}
    assert e.requests(base, details, "recover") == {"d"}
    extra = dict(a=(e.NEUTRAL, 1737), d=("REFUTES", 2000))
    assert e.decide(base, prior, details, sizes, extra, "scaled+recover") == dict(prior, d="REFUTES")
    assert e.decide(base, prior, details, sizes, extra, "full") == dict(prior, a=e.NEUTRAL)
    extra = dict(a=(e.NEUTRAL, 1736), d=(e.INVALID, 3072))
    assert e.decide(base, prior, details, sizes, extra, "scaled+recover") == dict(prior, a=e.NEUTRAL)
    extra["a"] = ("REFUTES", 1970)
    assert e.decide(base, prior, details, sizes, extra, "full+recover") == prior
    with pytest.raises(ValueError):
        e.requests(base, details, "unknown")


def test_selection_requires_gain_and_public_floor_then_prefers_fewer_calls():
    def local(n):
        return dict(overall=dict(n=100, correct=n, accuracy=n/100, macro_f1=.91), calls=10)

    def public(f):
        return dict(calls=10, **{s: dict(macro_f1=f) for s in ("anli", "control", "wanli")})

    d = {r: local(92) for r in (*e.RULES, "prior")}
    p = {r: public(.8) for r in (*e.RULES, "baseline")}
    d["recover"] = local(99)
    p["recover"] = public(.77)
    assert e.select(d, p) is None
    d["scaled"] = local(93)
    d["full+recover"] = dict(local(94), calls=20)
    assert e.select(d, p) == "scaled"
    d["full+recover"] = dict(local(95), calls=20)
    assert e.select(d, p) == "full+recover"
