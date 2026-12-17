"""Compare full and locally retrieved premises using a frozen public NLI encoder.

Use --download once to fetch the specified model revision into this project's
output directory. All classification runs locally on the GPU.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
LABEL_MAP = {"entailment": "SUPPORTS", "contradiction": "REFUTES", "neutral": "NOT ENOUGH INFO"}


def selected_premise(evidence, claim):
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", evidence)
    if len(sentences) <= 4:
        return evidence
    words = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))
    query = words(claim)
    bag = [words(s) for s in sentences]
    counts = Counter(w for b in bag for w in b)
    weights = {w: math.log((len(bag) + 1) / (n + 0.5)) for w, n in counts.items()}
    scores = [math.fsum(weights[w] for w in query & b) / max(1, len(b)) ** 0.25 for b in bag]
    selected = sorted(range(len(scores)), key=lambda i: -scores[i])[:4]
    return " ".join(sentences[i] for i in sorted(selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "outputs/benchmark_1209"
    local = root / "nli" / "deberta-v3-base"
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REVISION, local_dir=local, token=False,
                          allow_patterns=["*.json", "model.safetensors", "spm.model"],
                          ignore_patterns=["onnx/*"])
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(local, local_files_only=True).to("cuda").eval()
    labels = [LABEL_MAP[model.config.id2label[i].lower()] for i in range(3)]
    rows = [json.loads(line) for line in (root / "dev.jsonl").read_text(encoding="utf-8").splitlines()]
    output = root / "nli" / "deberta-dev"
    output.mkdir(parents=True, exist_ok=True)
    for method in ("full", "sentences"):
        rows.sort(key=lambda r: len(r["claim"]) + len(r["evidence"]))
        started = time.perf_counter()
        predictions = []
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset:offset + args.batch_size]
            premises = [r["evidence"] if method == "full" else selected_premise(r["evidence"], r["claim"]) for r in batch]
            tokens = tokenizer(premises, [r["claim"] for r in batch], return_tensors="pt",
                               truncation="only_first", max_length=512, padding=True).to("cuda")
            with torch.inference_mode():
                choices = model(**tokens).logits.argmax(dim=1).tolist()
            predictions.extend({"id": r["id"], "prediction": labels[i]} for r, i in zip(batch, choices))
        (output / f"{method}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions), encoding="utf-8")
        summary = {"model": MODEL, "revision": REVISION, "method": method, "rows": len(rows),
                   "correct": sum(p["prediction"] == r["label"] for p, r in zip(predictions, rows)),
                   "runtime_seconds": round(time.perf_counter() - started, 3)}
        (output / f"{method}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(summary, flush=True)


if __name__ == "__main__":
    main()
