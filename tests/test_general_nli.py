import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/general_nli"))
import final_eval
from judges import request
from score_external import score
from fallback import combine


def test_two_stage_judge_preserves_the_inputs():
    basic = request("X.", "Y.", "baseline")
    alternate = request("X.", "Y.", "possibilities")
    review = request("X.", "Y.", "review", "tentative answer")
    assert basic["messages"][1] == alternate["messages"][1]
    assert review["messages"][1]["content"].startswith(basic["messages"][1]["content"])
    assert review["messages"][1]["content"].endswith("tentative answer")
    assert basic["model"] == alternate["model"] == review["model"]


def test_blind_input_seal_before_scoring(tmp_path, monkeypatch):
    items = [("SUPPORTS", "SUPPORTS"), ("REFUTES", "REFUTES"), ("NOT ENOUGH INFO", "INVALID")]
    rows = [{"id": f"part_{n}", "claim": f"C{n}", "evidence": f"E{n}", "label": gold,
             "mechanism": "private"} for n, (gold, _) in enumerate(items)]
    f = {"source_sha256": "synthetic", "expected_n": 3, "accuracy_min": .9, "macro_f1_min": .88}
    monkeypatch.setattr(final_eval, "verified_freeze", lambda: f)
    monkeypatch.setattr(final_eval, "source_rows", lambda _: rows)
    monkeypatch.setattr(final_eval, "RUN", tmp_path / "input")
    monkeypatch.setattr(final_eval, "RESULT", tmp_path / "result")
    final_eval.publish(final_eval.RESULT / "freeze.json", final_eval.encoded(f))
    final_eval.prepare()
    inputs = list(map(json.loads, (final_eval.RUN / "input.jsonl").read_bytes().splitlines()))
    assert all(set(r) == {"claim", "evidence", "id"} and not r["id"].startswith("part") for r in inputs)
    with pytest.raises(FileNotFoundError):
        final_eval.score()
    preds = [{"id": final_eval.blind_id(r["id"]), "predicted_label": pred} for r, (_, pred) in zip(rows, items)]
    p = tmp_path / "answers.jsonl"
    p.write_bytes(final_eval.encoded(preds[0]))
    with pytest.raises(ValueError, match="exactly once"):
        final_eval.seal(p)
    p.write_bytes(b"".join(map(final_eval.encoded, preds)))
    final_eval.seal(p)
    final_eval.score()
    result = json.loads((final_eval.RESULT / "metrics.json").read_bytes())
    assert result["overall"]["n"] == 3 and result["overall"]["invalid"] == 1 and not result["passed"]
    preds[-1]["predicted_label"] = "NOT ENOUGH INFO"
    p.write_bytes(b"".join(map(final_eval.encoded, preds)))
    with pytest.raises(ValueError, match="differs"):
        final_eval.seal(p)


def test_external_subset_must_be_explicit(tmp_path):
    gold, preds = tmp_path / "g", tmp_path / "p"
    gold.write_text('{"id":"a","label":"SUPPORTS"}\n{"id":"b","label":"REFUTES"}\n', encoding="utf-8")
    preds.write_text('{"id":"a","predicted_label":"SUPPORTS"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="coverage"):
        score(gold, preds)
    assert score(gold, preds, subset=True)["metrics"]["accuracy"] == 1


def test_forced_fallback_preserves_valid_answers_and_requires_the_same_items(tmp_path):
    primary, forced = tmp_path / "primary", tmp_path / "forced"
    def write(path, pairs):
        path.write_bytes(b"".join(final_eval.encoded({"id":key, "predicted_label":value})
                                  for key,value in pairs))
    write(primary, [("a","SUPPORTS"), ("b","INVALID")])
    write(forced, [("b","REFUTES"), ("a","NOT ENOUGH INFO"), ("c","REFUTES")])
    with pytest.raises(ValueError, match="mismatched"):
        combine(primary, forced, tmp_path / "run")
    write(forced, [("b","REFUTES"), ("a","NOT ENOUGH INFO")])
    out = tmp_path / "run"
    combine(primary, forced, out)
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_bytes().splitlines()]
    assert [r["predicted_label"] for r in rows] == ["SUPPORTS","REFUTES"]
    assert json.loads((out / "routes.json").read_bytes())["fallback"] == 1


def test_candidate_cannot_change_after_external_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "RESULT", tmp_path)
    spec = {"model":"synthetic", "inference":{"strategy":"single"},
            "files":[], "external_evaluation":{"development":"synthetic"}}
    final_eval.publish(tmp_path / "selection.json", final_eval.encoded(final_eval.identity(spec)))
    assert final_eval.verify_selection(spec)["candidate"] == spec
    with pytest.raises(ValueError, match="differs"):
        final_eval.verify_selection({**spec, "inference":{"strategy":"invalid_fallback"}})


def test_freeze_recomputes_external_confirmation_on_synthetic_data(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "ROOT", tmp_path)
    monkeypatch.setattr(final_eval, "RESULT", tmp_path / "results/general_nli")
    monkeypatch.setattr(final_eval, "RUN", tmp_path / "outputs/general_nli/final")
    for name in ("scripts/general_nli/final_eval.py", "results/general_nli/protocol.md",
                 "src/ab_factcheck/metrics.py", "src/ab_factcheck/common.py"):
        final_eval.publish(tmp_path / name, b"synthetic fixture")
    spec = {"model":"synthetic", "inference":{"strategy":"single"}, "files":[],
            "external_evaluation":{"development":"synthetic"}}
    final_eval.publish(final_eval.RESULT / "selection.json", final_eval.encoded(final_eval.identity(spec)))
    gold = final_eval.RUN.parent / "public_panel/qual_gold.jsonl"
    answers = tmp_path / "qualification_predictions.jsonl"
    report = tmp_path / "qualification_report.json"
    labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"] * 48
    final_eval.publish(gold, b"".join(final_eval.encoded({"id":str(i), "label":y})
                                      for i,y in enumerate(labels)))
    final_eval.publish(answers, b"".join(final_eval.encoded({"id":str(i), "predicted_label":y})
                                         for i,y in enumerate(labels)))
    confirmation = {**spec, "external_confirmation":{"report":report.name, "predictions":answers.name}}
    report.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Qualification score"):
        final_eval.freeze(confirmation)
    report.write_bytes(final_eval.encoded(score(gold, answers)))
    final_eval.freeze(confirmation)
    assert final_eval.verified_freeze()["candidate"] == confirmation
