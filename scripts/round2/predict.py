"""Classify new claim/evidence JSONL with the selected offline pipeline."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from evaluate import route


METHODS = ("worlds", "sources", "references", "lexical")


def predict(claim, evidence):
    return route(claim, evidence, METHODS)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8-sig") as src, tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=args.output.parent, delete=False
    ) as dest:
        temp = Path(dest.name)
        try:
            for line_number, line in enumerate(src, 1):
                obj = json.loads(line)
                if not all(isinstance(obj.get(k), str) and obj[k].strip() for k in ("claim", "evidence")):
                    raise ValueError(f"Expected nonempty claim and evidence on line {line_number}")
                result = {"predicted_label": predict(obj["claim"], obj["evidence"])}
                if "id" in obj:
                    result["id"] = obj["id"]
                dest.write(json.dumps(result, ensure_ascii=False) + "\n")
            dest.close()
            # Publish a complete file without replacing a concurrent writer's output.
            os.link(temp, args.output)
        finally:
            dest.close()
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
