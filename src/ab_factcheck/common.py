"""Shared JSON, hashing and atomic artifact helpers."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .splitting import LABELS, inside, json_bytes, sha256

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ("basic", "challenge")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode("utf-8"))


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def atomic_bytes(path: Path, content: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, value) -> None:
    atomic_bytes(path, json_bytes(value))


def frozen_json(path: Path, value) -> None:
    content = json_bytes(value)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen artifact differs; use a new output directory: {path}")
    else:
        atomic_bytes(path, content)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    atomic_bytes(path, b"".join(json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")
                               + b"\n" for row in rows))
