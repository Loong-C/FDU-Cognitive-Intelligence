import json
import httpx
import pytest

from ab_factcheck.intranet_client import Client, MODEL, ServerStop
from ab_factcheck.nli import build_request, parse_response


def response_body(**updates):
    body = {"model": MODEL,
            "choices": [{"message": {"content": '{"relation":"NEUTRAL","justification":"Synthetic."}'},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}
    return {**body, **updates}


def request():
    return build_request(claim="Synthetic C", evidence="Synthetic E")


def test_cached_response_sends_once_and_keeps_key_out_of_receipt(tmp_path):
    calls = []
    def handle(req):
        assert req.headers["authorization"] == "Bearer private-test-key"
        calls.append(req)
        return httpx.Response(200, json=response_body(system_fingerprint="private-test-key"))
    client = Client(key="private-test-key", transport=httpx.MockTransport(handle))
    try:
        path = tmp_path / "r.json"
        first = client.receive(path, request(), "method")
        assert client.receive(path, request(), "method") == first
        assert len(calls) == 1
        assert "private-test-key" not in path.read_text()
        assert "[REDACTED]" in path.read_text()
        with pytest.raises(ServerStop, match="identity"):
            client.receive(path, request(), "other-method")
        modified = json.loads(path.read_text())
        modified["raw_response"] = "changed"
        path.write_text(json.dumps(modified))
        with pytest.raises(ServerStop, match="hash"):
            client.receive(path, request(), "method")
    finally:
        client.close()


def test_ambiguous_timeout_blocks_resumption(tmp_path):
    calls = []
    def handle(req):
        calls.append(req)
        raise httpx.ReadTimeout("unknown outcome")
    client = Client(key="test-key", transport=httpx.MockTransport(handle))
    try:
        path = tmp_path / "r.json"
        with pytest.raises(ServerStop, match="Ambiguous"):
            client.receive(path, request(), "method")
        assert path.with_suffix(".inflight").exists()
        with pytest.raises(ServerStop, match="Unfinished"):
            client.receive(path, request(), "method")
        assert len(calls) == 1
    finally:
        client.close()


def test_definite_connection_errors_have_bounded_retries(tmp_path):
    calls, delays = [], []
    def handle(req):
        calls.append(req)
        raise httpx.ConnectError("offline")
    client = Client(key="test-key", transport=httpx.MockTransport(handle), sleeper=delays.append)
    try:
        path = tmp_path / "r.json"
        with pytest.raises(ServerStop, match="exhausted"):
            client.receive(path, request(), "method")
        assert len(calls) == 3 and delays == [1, 2]
        assert not path.with_suffix(".inflight").exists()
    finally:
        client.close()


@pytest.mark.parametrize("body", [
    {}, [], response_body(choices=[]), response_body(choices=[{"message": None}]),
    response_body(usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 99}),
    response_body(choices=[{"message": {"content": "answer", "reasoning": "unexpected"},
                           "finish_reason": "stop"}])])
def test_bad_provider_response_is_saved_and_never_regenerated(tmp_path, body):
    calls = []
    def handle(req):
        calls.append(req)
        return httpx.Response(200, json=body)
    client = Client(key="test-key", transport=httpx.MockTransport(handle))
    try:
        path = tmp_path / "r.json"
        record = client.receive(path, request(), "method")
        assert parse_response(record)["predicted_label"] == "INVALID"
        assert client.receive(path, request(), "method") == record
        assert len(calls) == 1
        assert not path.with_suffix(".inflight").exists()
    finally:
        client.close()


def test_unparseable_http_200_is_retained(tmp_path):
    calls = []
    def handle(req):
        calls.append(req)
        return httpx.Response(200, text="broken response")
    client = Client(key="test-key", transport=httpx.MockTransport(handle))
    try:
        path = tmp_path / "r.json"
        record = client.receive(path, request(), "method")
        assert record["response_json"]["unparseable_response"] == "broken response"
        assert parse_response(record)["predicted_label"] == "INVALID"
        client.receive(path, request(), "method")
        assert len(calls) == 1
    finally:
        client.close()
