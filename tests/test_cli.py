import json
import httpx
import pytest

from ab_factcheck import cli
from ab_factcheck.common import read_jsonl, write_jsonl
from ab_factcheck.intranet_client import Client, MODEL


def inputs(path):
    write_jsonl(path, [{"id": "first", "claim": "Synthetic C", "evidence": "Synthetic E",
                       "label": "GOLD_MUST_NOT_LEAK", "mechanism": "HIDDEN_METADATA"},
                      {"id": "second", "claim": "Synthetic D", "evidence": "Synthetic F"}])


def test_dry_run_needs_no_credentials_or_client(tmp_path, monkeypatch):
    source, output = tmp_path / "input.jsonl", tmp_path / "run"
    inputs(source)
    def forbidden():
        raise AssertionError("Dry run constructed an HTTP client")
    monkeypatch.setattr(cli, "Client", forbidden)
    assert cli.main(["predict", "--input", str(source), "--output", str(output), "--dry-run"]) == 0
    requests = (output / "requests.jsonl").read_text()
    assert "GOLD_MUST_NOT_LEAK" not in requests and "HIDDEN_METADATA" not in requests
    assert len(read_jsonl(output / "requests.jsonl")) == 2
    assert not (output / "predictions.jsonl").exists()
    assert not (output / ".run.lock").exists()


def test_predict_resumes_from_receipts_and_rejects_changed_inputs(tmp_path, monkeypatch):
    source, output = tmp_path / "input.jsonl", tmp_path / "run"
    inputs(source)
    calls = []
    def handle(req):
        calls.append(req)
        text = '{"relation":"ENTAILMENT","justification":"Synthetic."}' if len(calls) == 1 else "bad JSON"
        return httpx.Response(200, json={"model": MODEL,
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}})
    monkeypatch.setattr(cli, "Client", lambda: Client(key="test-key", transport=httpx.MockTransport(handle)))
    assert cli.predict(source, output)["invalid"] == 1
    predictions = read_jsonl(output / "predictions.jsonl")
    assert [p["predicted_label"] for p in predictions] == ["SUPPORTS", "INVALID"]
    assert cli.predict(source, output)["invalid"] == 1
    assert len(calls) == 2
    before = (output / "requests.jsonl").read_bytes()
    write_jsonl(source, [{"claim": "changed", "evidence": "changed"}])
    with pytest.raises(ValueError, match="Frozen artifact differs"):
        cli.predict(source, output)
    assert (output / "requests.jsonl").read_bytes() == before
    assert not (output / ".run.lock").exists()


def test_rejects_nonempty_unrelated_output_directory(tmp_path):
    source, output = tmp_path / "input.jsonl", tmp_path / "run"
    inputs(source)
    output.mkdir()
    (output / "existing.txt").write_text("preserve")
    with pytest.raises(ValueError, match="empty output"):
        cli.predict(source, output, dry_run=True)
    assert (output / "existing.txt").read_text() == "preserve"
    assert not (output / "run.json").exists()


@pytest.mark.parametrize("text", [
    "", "[]", '{"claim":1,"evidence":"E"}', '{"claim":"C"}',
    '{"claim":"C","evidence":"E","id":null}',
    '{"claim":"C","evidence":"E","id":1}\n{"claim":"D","evidence":"F","id":1}',
    '{"claim":"C","claim":"D","evidence":"E"}',
])
def test_malformed_input_is_rejected_before_outputs(tmp_path, text):
    source, output = tmp_path / "input.jsonl", tmp_path / "run"
    source.write_text(text, encoding="utf-8")
    assert cli.main(["predict", "--input", str(source), "--output", str(output), "--dry-run"]) == 1
    assert not output.exists()
