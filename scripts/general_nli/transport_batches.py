"""Transfer large runs as bounded, resumable jobs without changing model requests."""

import json
from types import SimpleNamespace

from final_eval import encoded, publish, sha
from resident_judge import ensure, plan_job, run, saved_records, submit_remaining


def transport_size(batch):
    if not 1 <= batch <= 128:
        raise ValueError("Invalid generation batch size")
    return (480 // batch) * batch


def run_in_blocks(args):
    raw = args.input.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    size = transport_size(args.batch)
    if len(rows) <= size:
        return run(args)
    prior_rows = [] if args.prior is None else list(map(json.loads, args.prior.read_bytes().splitlines()))
    prior = {r["id"]:r for r in prior_rows}
    if len(prior) != len(prior_rows) or not prior.keys() <= {r["id"] for r in rows}:
        raise ValueError("Invalid review IDs in transport input")
    blocks = []
    for first in range(0, len(rows), size):
        folder = args.output / "blocks" / f"{first:06d}"
        chunk = rows[first:first + size]
        inputs = folder / "input.jsonl"
        publish(inputs, b"".join(map(encoded, chunk)))
        priors = [prior[r["id"]] for r in chunk if r["id"] in prior]
        prior_path = folder / "prior.jsonl" if priors else None
        if prior_path is not None:
            publish(prior_path, b"".join(map(encoded, priors)))
        blocks.append(SimpleNamespace(**{**vars(args), "input":inputs, "output":folder / "run", "prior":prior_path}))
    publish(args.output / "transport.json", encoded({"input_sha256":sha(raw), "n":len(rows),
            "block_size":size, "blocks":len(blocks), "generation_batch":args.batch}))

    # The NPU can finish submitted blocks even while the host is reconnecting.
    address = None
    for block in blocks:
        requests, job, key = plan_job(block)
        accepted = saved_records(requests, block.output)
        if len(accepted) < len(requests):
            address = address or ensure(args.device)
            submit_remaining(address, job, key, block.output, len(accepted))
    for i, block in enumerate(blocks, 1):
        run(block)
        print(f"Completed transport block {i}/{len(blocks)}", flush=True)
    expected = [r["id"] for r in rows]
    for filename in ("responses.jsonl", "predictions.jsonl"):
        data = b"".join((block.output / filename).read_bytes() for block in blocks)
        if [r["id"] for r in map(json.loads, data.splitlines())] != expected:
            raise ValueError("Transport blocks did not cover the submitted items in order")
        publish(args.output / filename, data)
