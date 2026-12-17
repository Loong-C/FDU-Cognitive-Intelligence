"""Read batches of independent chat requests from stdin on an Ascend inference host."""

import hashlib
import json
import sys
import traceback
from pathlib import Path


MODEL = Path("/root/ab_finetune27b_20261030/models/Qwen3.8-27B")
PREFIX = "GENERAL_NLI_RECORD "


def send(value):
    print(PREFIX + json.dumps(value, ensure_ascii=True), flush=True)


def main():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    engine = LLM(model=str(MODEL), tokenizer=str(MODEL), dtype="bfloat16", tensor_parallel_size=1,
                 max_model_len=6144, max_num_seqs=12, max_num_batched_tokens=6144,
                 enforce_eager=True, gpu_memory_utilization=.92, limit_mm_per_prompt={"image": 0, "video": 0}, seed=42)
    send({"event": "ready", "model": str(MODEL),
          "weight_manifest_sha256": hashlib.sha256((MODEL / "verified_download.json").read_bytes()).hexdigest()})
    for line in sys.stdin:
        batch = json.loads(line)
        data = batch["requests"]
        prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=batch["thinking"]) for r in data]
        params = SamplingParams(temperature=0, max_tokens=batch["max_tokens"], seed=42)
        output = engine.generate(prompts, params, use_tqdm=False)
        send({"event": "output", "records": [
            {"id": r["id"], "text": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
             "completion_tokens": len(o.outputs[0].token_ids), "prompt_tokens": len(o.prompt_token_ids)}
            for r, o in zip(data, output, strict=True)]})


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
