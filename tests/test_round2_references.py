"""Synthetic checks only; the round-2 data are never read by pytest."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/round2"))
from references import predict
from split import allocate


@pytest.mark.parametrize(("claim", "expected"), [
    ("In 2003, Anna Vale won a regional prize.", "SUPPORTS"),
    ("In 2008, Anna Vale won a regional prize.", "NOT ENOUGH INFO"),
    ("In 2003, Anna Vale did not win a regional prize.", "REFUTES"),
])
def test_relative_date(claim, expected):
    passage = "In 2000, Anna Vale and her brother Jack Vale graduated. Three years later, she won a regional prize."
    assert predict(claim, passage) == expected


def test_open_and_closed_set():
    claim = "Zora is one of Lila Grey's children."
    evidence = "Alba is one of Grey's children. Felix is one of Grey's children."
    assert predict(claim, evidence) == "NOT ENOUGH INFO"
    assert predict(claim, "Lila Grey has two children in total. " + evidence) == "REFUTES"
    assert predict(claim, evidence + " So is Zora.") == "SUPPORTS"


def test_hold_related_groups_together():
    rows = [{"id": f"r2a_{i}", "group": f"g{i}", "source_title": f"title{i}",
             "orig_id": f"origin{i}", "evidence": f"evidence{i}"} for i in range(30)]
    rows[1]["source_title"] = rows[0]["source_title"]
    rows[2]["evidence"] = rows[1]["evidence"]
    rows[3]["orig_id"] = rows[2]["orig_id"]
    a, _ = allocate(rows)
    b, _ = allocate(list(reversed(rows)))
    assert a == b
    assert len({a[r["id"]] for r in rows[:4]}) == 1
    assert len(set(a.values())) == 4
