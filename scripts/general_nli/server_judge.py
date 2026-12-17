"""Run general zero-shot judges on ID-keyed blind JSONL inputs using the project's 27B API."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

from ab_factcheck.common import digest, frozen_json
from ab_factcheck.intranet_client import Client
from ab_factcheck.nli import CONFIG, parse_response

from final_eval import encoded, publish, sha
from judges import request


def run(input_path, output, mode, workers):
    data = input_path.read_bytes()
    rows = list(map(json.loads, data.splitlines()))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Input IDs must be unique")
    sources = [Path(__file__), Path(__file__).with_name("judges.py"), CONFIG]
    ident = {"input": sha(data), "mode": mode, "sources": {p.name: sha(p.read_bytes()) for p in sources}}
    key = digest(ident)
    output.mkdir(parents=True, exist_ok=True)
    frozen_json(output / "identity.json", ident)
    client = Client()

    def classify(r):
        claim, evidence = r["claim"], r["evidence"]
        item = digest(r["id"])
        first = "baseline" if mode == "review" else mode
        payload = request(claim, evidence, first)
        record = client.receive(output / "receipts" / item / (first + ".json"), payload, key)
        result = parse_response(record)
        if mode == "review" and result["parse_status"] == "ok":
            payload = request(claim, evidence, "review", record["raw_response"])
            record = client.receive(output / "receipts" / item / "review.json", payload, key)
            result = parse_response(record)
        return {"id": r["id"], "predicted_label": result["predicted_label"]}

    predictions = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            for row in rows:
                pending.append(pool.submit(classify, row))
                if len(pending) >= workers:
                    predictions.append(pending.popleft().result())
                    if len(predictions) % 100 == 0:
                        print(f"{len(predictions)}/{len(rows)}", flush=True)
            predictions.extend(future.result() for future in pending)
    finally:
        client.close()
    publish(output / "predictions.jsonl", b"".join(encoded(x) for x in predictions))
    print("Completed", len(predictions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["baseline", "possibilities", "review"], default="baseline")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    run(args.input, args.output, args.mode, args.workers)
