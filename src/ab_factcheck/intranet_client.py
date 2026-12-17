"""Intranet HTTP client with immutable receipts and conservative resumption."""
import json
import math
import os
from pathlib import Path
import time

import httpx

from .common import atomic_json, digest, frozen_json, now
from .validation import nonthinking_check

ENDPOINT = "http://10.176.30.103:20027/v1"
MODEL = "qwen38-27b"
KEY_FILE = "C:/Users/hp/Documents/WeChat Files/wxid_f369scgx0twr12/FileStorage/File/2026-10/key.txt"


def key_value():
    key = os.getenv("QWEN_API_KEY", "").strip()
    if not key:
        try:
            key = Path(os.getenv("QWEN_API_KEY_FILE", KEY_FILE)).read_text(
                encoding="utf-8-sig").strip()
        except OSError:
            raise ValueError("Set QWEN_API_KEY or QWEN_API_KEY_FILE before prediction") from None
    if not key or "\n" in key or "\r" in key:
        raise ValueError("Invalid server credential format")
    return key


class ServerStop(RuntimeError):
    pass


class Client:
    def __init__(self, *, key=None, transport=None, sleeper=time.sleep):
        self.key = key if key is not None else key_value()
        if not isinstance(self.key, str) or not self.key or "\n" in self.key or "\r" in self.key:
            raise ValueError("Invalid server credential format")
        self.sleeper = sleeper
        self.http = httpx.Client(base_url=ENDPOINT + "/", trust_env=False,
                                 follow_redirects=False,
                                 timeout=httpx.Timeout(180, connect=15), transport=transport)

    def close(self):
        self.http.close()

    def _redact(self, value):
        if isinstance(value, str):
            return value.replace(self.key, "[REDACTED]")
        if isinstance(value, list):
            return [self._redact(item) for item in value]
        if isinstance(value, dict):
            return {key: self._redact(item) for key, item in value.items()}
        return value

    def receive(self, path: Path, payload: dict, freeze_hash: str) -> dict:
        path = Path(path)
        if (payload.get("model") != MODEL
                or payload.get("chat_template_kwargs") != {"enable_thinking": False}
                or payload.get("stream") is not False):
            raise ServerStop("Model or nonthinking request mismatch")
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            expected = digest({k: v for k, v in record.items() if k != "record_sha256"})
            if (record.get("record_sha256") != expected
                    or record.get("request_payload") != payload
                    or record.get("freeze_sha256") != freeze_hash):
                raise ServerStop("Cached receipt identity or hash mismatch")
            return record
        inflight = path.with_suffix(".inflight")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Exclusive creation prevents two processes from sending the same request.
            with inflight.open("x", encoding="utf-8") as marker:
                json.dump({"request_sha256": digest(payload), "started": now()}, marker)
        except FileExistsError:
            raise ServerStop("Unfinished request; no automatic resend") from None
        attempts = []
        for index in range(3):
            attempt = {"requested_at": now()}
            attempts.append(attempt)
            start = time.perf_counter()
            try:
                response = self.http.post("chat/completions",
                                          headers={"Authorization": "Bearer " + self.key},
                                          json=payload)
            except httpx.TransportError as exc:
                definite = isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
                attempt.update(error_type=type(exc).__name__, ambiguous=not definite)
                atomic_json(path.with_suffix(".error.json"), {"attempts": attempts})
                if not definite:
                    raise ServerStop("Ambiguous transport failure; no automatic resend") from None
                if index == 2:
                    inflight.unlink()
                    raise ServerStop("Bounded connection retries exhausted") from None
                self.sleeper(2 ** index)
                continue
            attempt.update(http_status=response.status_code, responded_at=now(),
                           latency=time.perf_counter() - start)
            if response.status_code != 200:
                attempt["body"] = self._redact(response.text[:2000])
                atomic_json(path.with_suffix(".error.json"), {"attempts": attempts})
                if response.status_code in (429, 500, 502, 503, 504) and index < 2:
                    try:
                        delay = float(response.headers.get("retry-after", "2"))
                    except ValueError:
                        delay = 2
                    if math.isfinite(delay) and delay <= 60:
                        self.sleeper(max(delay, 2 ** index))
                        continue
                inflight.unlink()
                raise ServerStop(f"HTTP {response.status_code}; error receipt retained")
            try:
                body = self._redact(response.json())
            except ValueError:
                body = {"unparseable_response": self._redact(response.text)}
            record = self._record(body, payload, freeze_hash, attempts)
            record["record_sha256"] = digest(record)
            frozen_json(path, record)
            inflight.unlink()
            return record
        raise ServerStop("No response")

    @staticmethod
    def _record(body, payload, freeze_hash, attempts):
        response = body if isinstance(body, dict) else {}
        choices = response.get("choices", [])
        valid_choices = isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict)
        choice = choices[0] if valid_choices else {}
        message = choice.get("message", {})
        message = message if isinstance(message, dict) else {}
        usage = response.get("usage", {})
        usage = usage if isinstance(usage, dict) else {}
        check = nonthinking_check(response)
        issues = []
        if response.get("model") != MODEL:
            issues.append("MODEL_MISMATCH")
        if not check["passed"]:
            issues.append("THINKING_OBSERVED")
        if not valid_choices:
            issues.append("CHOICE_COUNT")
        if not isinstance(message.get("content"), str):
            issues.append("MISSING_CONTENT")
        if not all(type(usage.get(k)) is int and usage[k] >= 0
                   for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
            issues.append("BAD_USAGE")
        elif usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
            issues.append("BAD_USAGE_SUM")
        return {"request_payload": payload, "freeze_sha256": freeze_hash,
                "requested_at": attempts[0]["requested_at"], "response_json": body,
                "raw_response": message.get("content"), "finish_reason": choice.get("finish_reason"),
                "actual_model_id": response.get("model"),
                "system_fingerprint": response.get("system_fingerprint"),
                "usage": usage, "nonthinking_validation": check,
                "provider_validation_issues": issues, "attempts": attempts}
