"""Run a resident candidate over complete claims and context-budgeted premises."""

import argparse
import json
from argparse import Namespace
from importlib.metadata import version
from pathlib import Path

import resident_judge
from context_budget import ContextOverflow, EvidenceWindow, merge_window_labels, split_evidence, tokenizer_prompt_size
from final_eval import encoded, publish, sha


HERE = Path(__file__).resolve().parent
TOKENIZER_DIR = resident_judge.ROOT / "outputs/general_nli/backend/tokenizer"
CONTEXT_LIMIT = 6144
MODEL_MANIFEST_SHA256 = "9956bbc4593869ca74d607bfcd31335760aa1950cb6f297f33ea3f0b1537f096"


def load_tokenizer(directory):
    from transformers import AutoTokenizer

    directory = directory.resolve(strict=True)
    if not (directory / "tokenizer.json").is_file():
        raise ValueError("Supply the verified local model tokenizer directory")
    manifest_bytes = (directory / "verified_download.json").read_bytes()
    if sha(manifest_bytes) != MODEL_MANIFEST_SHA256:
        raise ValueError("Unexpected model download manifest")
    manifest = {f["Path"]: f["Sha256"] for f in json.loads(manifest_bytes)["files"]}
    required = {"tokenizer.json", "config.json", "tokenizer_config.json", "chat_template.jinja"}
    names = {"tokenizer.json", "config.json", "tokenizer_config.json", "special_tokens_map.json",
             "added_tokens.json", "vocab.json", "merges.txt", "chat_template.json"}
    paths = [p for p in directory.rglob("*") if p.is_file() and (p.name in names or p.suffix == ".jinja")]
    digests = {p.relative_to(directory).as_posix(): sha(p.read_bytes()) for p in paths}
    if not required <= digests.keys() or any(value != manifest.get(key) for key, value in digests.items()):
        raise ValueError("Tokenizer assets differ from the original model manifest")
    identity = {"files_sha256": digests, "manifest_sha256": MODEL_MANIFEST_SHA256,
                "transformers": version("transformers"), "tokenizers": version("tokenizers"),
                "jinja2": version("jinja2")}
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    if not tok.is_fast or not tok.get_chat_template():
        raise ValueError("The original fast tokenizer and chat template are required")
    return tok, identity


def lines(rows):
    return b"".join(encoded(row) for row in rows)


def plan(rows, prior, args, tokenizer, settings):
    original_ids = {r["id"] for r in rows}
    prefix = "__nli_window_"
    while any(k.startswith(prefix) for k in original_ids):
        prefix += "_"
    jobs, drafts, routes = [], [], []
    reserve = settings["budget"]
    for i, row in enumerate(rows):
        key, claim, evidence = row["id"], row["claim"], row["evidence"]
        previous = prior.get(key)

        def messages(c, e):
            return resident_judge.candidate_messages({"id": key, "claim": c, "evidence": e}, args.mode, previous)

        count = tokenizer_prompt_size(tokenizer, messages, enable_thinking=settings["thinking"])
        full_size = count(claim, evidence)
        if full_size + reserve <= args.context_limit:
            windows = [EvidenceWindow(claim, evidence, 0, len(evidence), full_size)]
        else:
            try:
                windows = split_evidence(claim, evidence, prompt_size=count, context_limit=args.context_limit,
                                         output_reserve=reserve, overlap_chars=args.overlap_chars)
            except ContextOverflow as exc:
                routes.append({"id": key, "windows": [], "reason": str(exc), "full_prompt_tokens": full_size})
                continue

        spans = []
        for j, w in enumerate(windows):
            window_id = key if len(windows) == 1 else f"{prefix}{i}_{j}"
            jobs.append({"id": window_id, "claim": w.claim, "evidence": w.evidence})
            spans.append({"id": window_id, "start": w.start, "end": w.end, "prompt_tokens": w.prompt_size})
            if previous is not None:
                drafts.append({"id": window_id, "text": previous})
        routes.append({"id": key, "windows": spans, "full_prompt_tokens": full_size})
    return jobs, drafts, routes


def read_records(path, expected_ids):
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    if [r["id"] for r in rows] != expected_ids:
        raise ValueError(f"Incomplete, duplicate, or reordered backend output in {path.name}")
    return {r["id"]: r for r in rows}


def run(args, *, runner=None, tokenizer_loader=load_tokenizer):
    settings = resident_judge.candidate_settings(args.mode, args.max_tokens)
    if not 0 < settings["budget"] < args.context_limit <= CONTEXT_LIMIT:
        raise ValueError("Completion budget must fit within the resident's 6144-token context")
    if args.overlap_chars < 0 or not 1 <= args.batch <= 128:
        raise ValueError("Invalid overlap or batch size")
    raw = args.input.read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    if not rows or any(set(r) != {"id", "claim", "evidence"} or
                       not all(isinstance(v, str) for v in r.values()) for r in rows):
        raise ValueError("Expected JSONL with string id, claim and evidence")
    keys = {r["id"] for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate input IDs")
    prior_raw = args.prior.read_bytes() if args.prior else b""
    prior_rows = list(map(json.loads, prior_raw.splitlines()))
    prior = {r["id"]: r["text"].rsplit("</think>", 1)[-1].strip() for r in prior_rows}
    if len(prior) != len(prior_rows) or not prior.keys() <= keys or (args.mode == "review" and prior.keys() != keys):
        raise ValueError("Prior IDs do not match inputs")
    tok, tokenizer_id = tokenizer_loader(args.tokenizer_dir)
    sources = [HERE / name for name in ("budgeted_judge.py", "context_budget.py", "resident_judge.py",
                                       "resident.py", "ssh_judge.py", "ssh_transport.py", "final_eval.py")]
    if args.mode in {"fewshot", "fewshot-think"}:
        sources.append(HERE / "fewshot.py")
    if args.mode == "historical":
        sources.append(resident_judge.ROOT / "configs/methods/nli.json")
    identity = {"mode": args.mode, "settings": settings, "batch": args.batch, "context_limit": args.context_limit,
                "overlap_chars": args.overlap_chars, "input_sha256": sha(raw), "prior_sha256": sha(prior_raw),
                "tokenizer": tokenizer_id, "source_sha256": {
                    path.relative_to(resident_judge.ROOT).as_posix(): sha(path.read_bytes()) for path in sources}}
    publish(args.output / "identity.json", encoded(identity))
    jobs, drafts, routes = plan(rows, prior, args, tok, settings)
    work = args.output / "windows"
    publish(args.output / "routes.jsonl", lines(routes))
    publish(work / "input.jsonl", lines(jobs))
    if drafts:
        publish(work / "prior.jsonl", lines(drafts))
    records, predictions = {}, {}
    if jobs:
        inner = Namespace(input=work / "input.jsonl", output=work / "run", mode=args.mode, max_tokens=args.max_tokens,
                          batch=args.batch, device=args.device, prior=work / "prior.jsonl" if drafts else None)
        (runner or resident_judge.run)(inner)
        expected = [r["id"] for r in jobs]
        records = read_records(inner.output / "responses.jsonl", expected)
        predictions = read_records(inner.output / "predictions.jsonl", expected)

    merged, responses = [], []
    for route in routes:
        spans = route["windows"]
        labels = []
        for span in spans:
            key = span["id"]
            if records[key]["prompt_tokens"] != span["prompt_tokens"]:
                raise ValueError("Resident token count differs from the local tokenizer")
            labels.append(predictions[key]["predicted_label"])
        label = merge_window_labels(labels, expected_windows=len(spans)) if spans else "INVALID"
        merged.append({"id": route["id"], "predicted_label": label})
        if len(spans) == 1:
            responses.append(records[spans[0]["id"]])
        else:
            # The source model outputs remain available in windows/run/responses.jsonl.
            responses.append({"id": route["id"], "text": f"Windowed decision: {label}", "predicted_label": label,
                              "finish_reason": "window_merge" if spans else "context_overflow", "window_count": len(spans)})
    publish(args.output / "responses.jsonl", lines(responses))
    publish(args.output / "predictions.jsonl", lines(merged))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", required=True, choices=resident_judge.MODES)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--device", type=int, choices=range(6), default=2)
    parser.add_argument("--tokenizer-dir", type=Path, default=TOKENIZER_DIR)
    parser.add_argument("--context-limit", type=int, default=CONTEXT_LIMIT)
    parser.add_argument("--overlap-chars", type=int, default=160)
    run(parser.parse_args())
