"""The frozen, single-call NLI request and deterministic label mapping."""
from copy import deepcopy
import json

from .common import ROOT
from .validation import strict_json

CONFIG = ROOT / "configs/methods/nli.json"
RELATIONS = {"ENTAILMENT": "SUPPORTS", "CONTRADICTION": "REFUTES",
             "NEUTRAL": "NOT ENOUGH INFO"}


def load_method() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def build_request(*, claim: str, evidence: str, method: dict | None = None) -> dict:
    if not isinstance(claim, str) or not isinstance(evidence, str):
        raise ValueError("claim and evidence must be strings")
    payload = deepcopy((method or load_method())["request_template"])
    # Format the template once; braces inside supplied text remain literal.
    payload["messages"][1]["content"] = payload["messages"][1]["content"].format(
        claim=claim, evidence=evidence)
    return payload


def parse_response(record: dict) -> dict:
    invalid = {"predicted_label": "INVALID", "parse_status": "invalid", "justification": None}
    if record.get("provider_validation_issues") or record.get("finish_reason") != "stop":
        return {**invalid, "parse_error": "provider_or_finish"}
    try:
        value = strict_json(record["raw_response"])
        if (not isinstance(value, dict) or set(value) != {"relation", "justification"}
                or not isinstance(value["relation"], str)
                or value["relation"] not in RELATIONS
                or not isinstance(value["justification"], str)):
            raise ValueError("Invalid NLI schema")
    except (ValueError, TypeError, KeyError):
        return {**invalid, "parse_error": "schema"}
    return {"predicted_label": RELATIONS[value["relation"]], "parse_status": "ok",
            "parse_error": None, "justification": value["justification"]}
