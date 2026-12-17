"""Strict JSON parsing and nonthinking response validation."""
import json
import re


def strict_json(text):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Non-JSON constant: {value}")

    return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid_constant)


def nonthinking_check(response: dict) -> dict:
    """Inspect generation as received; never strip reasoning from the answer."""
    issues = []
    choices = response.get("choices", [])
    if not isinstance(choices, list):
        choices = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message", {})
        if not isinstance(message, dict):
            continue
        for key in ("reasoning_content", "reasoning"):
            if message.get(key) not in (None, "", []):
                issues.append(key)
        content = message.get("content")
        if isinstance(content, str):
            cleaned = re.sub(r"<think>\s*</think>", "", content, flags=re.I)
            if re.search(r"</?think\b", cleaned, flags=re.I):
                issues.append("nonempty_or_unclosed_think")

    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("reasoning_tokens", "thinking_tokens") and item not in (None, 0):
                    issues.append(key)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(response.get("usage", {}))
    return {"passed": not issues, "issues": issues, "policy": "inspect_raw_no_stripping_v1"}
