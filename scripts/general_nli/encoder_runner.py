"""Offline three-way NLI with a public DeBERTa encoder and optional evidence windows."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer


RELATIONS = {
    "entailment": "SUPPORTS",
    "neutral": "NOT ENOUGH INFO",
    "contradiction": "REFUTES",
}


def read_rows(raw):
    rows = []
    ids = set()
    for n, line in enumerate(raw.splitlines(), 1):
        row = json.loads(line)
        if not all(isinstance(row.get(key), str) for key in ("claim", "evidence")):
            raise ValueError(f"Expected claim and evidence strings at row {n}")
        if not isinstance(row.get("id"), (str, int)) or row["id"] in ids:
            raise ValueError(f"Missing or duplicate ID at row {n}")
        ids.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError("Empty input")
    return rows


class Encoder:
    def __init__(self, model_dir, device):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.float32
        ).to(self.device).eval()
        cfg = self.model.config
        if cfg.model_type != "deberta-v2" or cfg.type_vocab_size != 0:
            raise ValueError("Expected a DeBERTa-v3 pair classifier without segment embeddings")
        self.labels = [cfg.id2label[i].lower() for i in range(cfg.num_labels)]
        if len(self.labels) != 3 or set(self.labels) != set(RELATIONS):
            raise ValueError(f"Unexpected checkpoint relation labels: {self.labels}")
        self.max_length = int(cfg.max_position_embeddings)
        # This explicit template lets long premises be windowed using original token IDs.
        # Verify it against the checkpoint tokenizer before using it on user inputs.
        a, b = "An example.", "It is an example."
        if self.pair(self.tokens(a), self.tokens(b)) != self.tokenizer(a, b)["input_ids"]:
            raise ValueError("Checkpoint uses a different premise/hypothesis pair template")

    def tokens(self, text):
        return self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]

    def pair(self, premise, hypothesis):
        tok = self.tokenizer
        return [tok.cls_token_id, *premise, tok.sep_token_id, *hypothesis, tok.sep_token_id]

    def windows(self, row, strategy):
        premise = self.tokens(row["evidence"])
        claim = self.tokens(row["claim"])
        # When the pair overflows, reserve up to half of the token budget for
        # evidence. Short premises leave their entire unused share for the claim.
        budget = self.max_length - 3
        claim_limit = budget - min(len(premise), budget // 2)
        claim_cut = len(claim) > claim_limit
        claim = claim[:claim_limit]
        capacity = budget - len(claim)
        pair_ids = [self.pair(premise[:capacity], claim)]
        if strategy == "window" and len(premise) > capacity:
            overlap = min(96, capacity // 4)
            start = 0
            while start + capacity < len(premise):
                start += capacity - overlap
                pair_ids.append(self.pair(premise[start : start + capacity], claim))
        return pair_ids, len(premise) > capacity, claim_cut

    @torch.inference_mode()
    def predict(self, rows, strategy, batch_size):
        workloads = []
        row_stats = []
        for idx, row in enumerate(rows):
            pairs, overflow, claim_cut = self.windows(row, strategy)
            row_stats.append((len(pairs), overflow, claim_cut))
            workloads.extend((idx, window, pair) for window, pair in enumerate(pairs))
        # Group similar lengths to reduce padding. Resolve ties by original window order.
        workloads.sort(key=lambda item: len(item[2]))
        estimates = [[] for _ in rows]
        neutral = self.labels.index("neutral")
        for start in range(0, len(workloads), batch_size):
            batch = workloads[start : start + batch_size]
            inputs = self.tokenizer.pad(
                {"input_ids": [item[2] for item in batch]}, padding=True,
                return_tensors="pt", verbose=False,
            ).to(self.device)
            logits = self.model(**inputs).logits
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite encoder output")
            for (idx, window, _), scores in zip(batch, logits.tolist()):
                margin = max(x for i, x in enumerate(scores) if i != neutral) - scores[neutral]
                estimates[idx].append((margin, -window, scores))
        answers = []
        for row, candidates, (n_windows, overflow, claim_cut) in zip(rows, estimates, row_stats):
            _, neg_window, scores = max(candidates)
            relation = self.labels[max(range(len(scores)), key=scores.__getitem__)]
            answers.append({
                "id": row["id"], "predicted_label": RELATIONS[relation],
                "logits": dict(zip(self.labels, scores)), "window_count": n_windows,
                "selected_window": -neg_window, "evidence_overflow": overflow,
                "claim_truncated": claim_cut,
            })
        return answers


def write_atomic(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(blob)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--strategy", choices=["direct", "window"], default="direct")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.batch_size < 1 or args.input.resolve() == args.output.resolve():
        p.error("Supply a positive batch size and separate input/output paths")
    raw = args.input.read_bytes()
    rows = read_rows(raw)
    load_start = time.perf_counter()
    encoder = Encoder(args.model, args.device)
    if encoder.device.type == "cuda":
        torch.cuda.synchronize(encoder.device)
    pred_start = time.perf_counter()
    answers = encoder.predict(rows, args.strategy, args.batch_size)
    elapsed = time.perf_counter() - pred_start
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in answers).encode()
    write_atomic(args.output, blob)
    with (args.model / "model.safetensors").open("rb") as file:
        model_hash = hashlib.file_digest(file, "sha256").hexdigest()
    stats = {
        "strategy": args.strategy, "model_sha256": model_hash,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(raw).hexdigest(), "output_sha256": hashlib.sha256(blob).hexdigest(),
        "rows": len(rows), "load_seconds": pred_start - load_start,
        "inference_seconds": elapsed, "examples_per_second": len(rows) / elapsed,
        "evidence_overflows": sum(r["evidence_overflow"] for r in answers),
        "claims_truncated": sum(r["claim_truncated"] for r in answers),
        "total_windows": sum(r["window_count"] for r in answers),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "device": str(encoder.device), "dtype": "float32", "batch_size": args.batch_size,
    }
    if encoder.device.type == "cuda":
        stats["gpu"] = torch.cuda.get_device_name(encoder.device)
    write_atomic(args.output.with_name(args.output.name + ".meta.json"), (json.dumps(stats, indent=2) + "\n").encode())
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
