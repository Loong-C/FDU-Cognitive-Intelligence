"""Single-call NLI inference over explicit JSONL inputs."""
import argparse
import json
from pathlib import Path
import sys

from .common import digest, frozen_json, write_jsonl
from .intranet_client import Client, ServerStop
from .nli import build_request, load_method, parse_response
from .validation import strict_json


def load_inputs(path: Path) -> list[dict]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = strict_json(line)
                if (not isinstance(row, dict) or not isinstance(row.get("claim"), str)
                        or not isinstance(row.get("evidence"), str)):
                    raise ValueError("Expected claim/evidence strings")
                sample_id = row.get("id", line_number)
                if type(sample_id) not in (str, int):
                    raise ValueError("id must be a string or integer")
                identity = (type(sample_id), sample_id)
                if identity in seen:
                    raise ValueError("Duplicate id")
                seen.add(identity)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid input at line {line_number}: {exc}") from None
            rows.append({"id": sample_id, "claim": row["claim"], "evidence": row["evidence"]})
    if not rows:
        raise ValueError("Input JSONL contains no rows")
    return rows


def predict(input_path: Path, output: Path, *, dry_run=False) -> dict:
    rows = load_inputs(input_path)
    method = load_method()
    requests = [build_request(claim=row["claim"], evidence=row["evidence"], method=method)
                for row in rows]
    identity = {"format": "ab-nli-run-v1", "input_sha256": digest(rows),
                "method_sha256": digest(method), "rows": len(rows)}
    # A separate lock covers manifest and derived files; receipts also have per-call locks.
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".run.lock"
    try:
        with lock.open("x", encoding="utf-8") as stream:
            stream.write("A prediction process owns this directory.\n")
    except FileExistsError:
        raise ValueError("Output directory is locked; check for an active/interrupted run") from None
    client = None
    try:
        manifest = output / "run.json"
        if not manifest.exists() and any(path.name != lock.name for path in output.iterdir()):
            raise ValueError("Use an empty output directory or an existing matching NLI run")
        frozen_json(manifest, identity)
        write_jsonl(output / "requests.jsonl", [
            {"id": row["id"], "request_payload": payload} for row, payload in zip(rows, requests)])
        if dry_run:
            return {"rows": len(rows), "dry_run": True, "output": str(output)}
        client = Client()
        predictions = []
        for index, (row, payload) in enumerate(zip(rows, requests), 1):
            receipt = output / "receipts" / f"{index:06d}.json"
            record = client.receive(receipt, payload, identity["method_sha256"])
            predictions.append({"id": row["id"], **parse_response(record),
                                "receipt": receipt.relative_to(output).as_posix(),
                                "usage": record["usage"]})
            write_jsonl(output / "predictions.jsonl", predictions)
        return {"rows": len(rows), "invalid": sum(r["parse_status"] != "ok" for r in predictions),
                "dry_run": False, "output": str(output)}
    finally:
        if client is not None:
            client.close()
        lock.unlink()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("predict", help="Predict labels from claim/evidence JSONL")
    command.add_argument("--input", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path, help="New or matching run directory")
    command.add_argument("--dry-run", action="store_true", help="Write requests without credentials or HTTP")
    args = parser.parse_args(argv)
    try:
        result = predict(args.input, args.output, dry_run=args.dry_run)
    except (OSError, ValueError, ServerStop) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
