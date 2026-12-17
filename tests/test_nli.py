import json
import pytest

from ab_factcheck.common import digest
from ab_factcheck.nli import build_request, parse_response
from ab_factcheck.validation import nonthinking_check


def record(text, **changes):
    return {"raw_response": text, "finish_reason": "stop", "provider_validation_issues": [], **changes}


def test_request_matches_pre_cleanup_frozen_protocol():
    payload = build_request(claim='A {claim} "X"\n中', evidence='E\n{evidence}')
    # Computed independently from the historical recommended_method.json before cleanup.
    assert digest(payload) == "0684b4d87d40307b0c7ef25c6ebd66154ed4fc6e6c6c7344c2c75f94b0f25ef9"
    schema = payload["response_format"]["json_schema"]["schema"]
    assert list(schema["properties"]) == ["justification", "relation"]
    assert schema["required"] == ["justification", "relation"]
    with pytest.raises(TypeError):
        build_request(claim="C", evidence="E", gold_label="SUPPORTS")
    with pytest.raises(ValueError):
        build_request(claim={}, evidence="E")


@pytest.mark.parametrize("relation,label", [
    ("ENTAILMENT", "SUPPORTS"), ("CONTRADICTION", "REFUTES"), ("NEUTRAL", "NOT ENOUGH INFO")])
def test_relation_mapping(relation, label):
    result = parse_response(record(json.dumps({"relation": relation, "justification": "Synthetic reason."})))
    assert result["predicted_label"] == label
    assert result["parse_status"] == "ok"


@pytest.mark.parametrize("text", [
    "", "not json", "[]", "null", '{"relation":"NEUTRAL"}',
    '{"relation":"UNKNOWN","justification":"x"}',
    '{"relation":[],"justification":"x"}',
    '{"relation":"NEUTRAL","justification":2}',
    '{"relation":"NEUTRAL","justification":"x","extra":true}',
    '{"relation":"NEUTRAL","relation":"ENTAILMENT","justification":"x"}',
    '{"relation":"NEUTRAL","justification":NaN}',
])
def test_invalid_json_or_schema_is_not_repaired(text):
    assert parse_response(record(text))["predicted_label"] == "INVALID"


@pytest.mark.parametrize("changes", [
    {"finish_reason": "length"}, {"finish_reason": None},
    {"provider_validation_issues": ["THINKING_OBSERVED"]}])
def test_received_invalid_outputs_count_as_invalid(changes):
    assert parse_response(record('{"relation":"NEUTRAL","justification":"x"}',
                                 **changes))["predicted_label"] == "INVALID"


@pytest.mark.parametrize("message,usage", [
    ({"content": "<think>reason</think>answer"}, {}),
    ({"content": "<think>unfinished"}, {}),
    ({"content": "answer", "reasoning_content": "reason"}, {}),
    ({"content": "answer"}, {"completion_tokens_details": {"reasoning_tokens": 1}})])
def test_nonthinking_validation_checks_raw_response(message, usage):
    response = {"choices": [{"message": message}], "usage": usage}
    assert not nonthinking_check(response)["passed"]
