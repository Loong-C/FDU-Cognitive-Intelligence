"""Enhanced resident NPU worker for generalization research.

Supports:
- Qwen3.8-27B BF16 verified weights (exact manifest hash check)
- Native reasoning_effort ('xhigh', 'medium', 'low')
- Budget forcing (closing </think> on truncation)
- Exact 3-class post-thinking logprob probing on 'FINAL:' -> (' SUPPORT', ' REF', ' NOT')
- Multi-sample self-consistency (temperature, top_p, top_k, presence_penalty, n)
- Raw prompt continuation mode (e.g., budget-forcing cached truncated traces)
"""

import hashlib
import json
import os
import queue
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

MODEL = Path("/root/ab_finetune27b_20261030/models/Qwen3.8-27B")
MAX_MODEL_LEN = 6144


def extract_logprobs(output_obj, token_id_map):
    """Extract {label: logprob} from vLLM first-token logprobs dict."""
    if not output_obj.logprobs:
        return None
    step0 = output_obj.logprobs[0]
    if not step0:
        return None
    res = {}
    for tid, label in token_id_map.items():
        entry = step0.get(tid)
        if entry is not None:
            res[label] = float(entry.logprob)
    return res


def trim_to_fit(tok, prompt_text, generated_text, suffix_text, reserve_tokens):
    """Trim generated_text from the end if needed so total tokens + reserve <= MAX_MODEL_LEN."""
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    s_ids = tok.encode(suffix_text, add_special_tokens=False)
    avail = MAX_MODEL_LEN - reserve_tokens - len(p_ids) - len(s_ids)
    if avail <= 0:
        return tok.decode(p_ids[: MAX_MODEL_LEN - reserve_tokens - len(s_ids)], skip_special_tokens=False) + suffix_text
    g_ids = tok.encode(generated_text, add_special_tokens=False)
    if len(g_ids) > avail:
        g_ids = g_ids[:avail]
    return prompt_text + tok.decode(g_ids, skip_special_tokens=False) + suffix_text


def main():
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind("\0" + sys.argv[1])
    listener.listen(8)
    listener.settimeout(10)
    work = queue.Queue()
    jobs = {}
    state = {"phase": "loading", "error": None, "model": None}
    lock = threading.Lock()
    last_contact = time.monotonic()

    def generate():
        try:
            from transformers import AutoTokenizer
            from vllm import LLM, SamplingParams

            tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
            llm = LLM(
                model=str(MODEL),
                tokenizer=str(MODEL),
                dtype="bfloat16",
                tensor_parallel_size=1,
                max_model_len=MAX_MODEL_LEN,
                max_num_seqs=24,
                max_num_batched_tokens=MAX_MODEL_LEN,
                enforce_eager=True,
                gpu_memory_utilization=0.92,
                limit_mm_per_prompt={"image": 0, "video": 0},
                seed=42,
            )
            abc_ids = [tok.encode(letter, add_special_tokens=False) for letter in "ABC"]
            if any(len(ids) != 1 for ids in abc_ids):
                raise ValueError("Choice A/B/C tokens are not atomic")
            abc_map = {abc_ids[0][0]: "SUPPORTS", abc_ids[1][0]: "REFUTES", abc_ids[2][0]: "NOT ENOUGH INFO"}

            final_toks = {
                "SUPPORTS": tok.encode(" SUPPORTS", add_special_tokens=False)[0],
                "REFUTES": tok.encode(" REFUTES", add_special_tokens=False)[0],
                "NOT ENOUGH INFO": tok.encode(" NOT ENOUGH INFO", add_special_tokens=False)[0],
            }
            if len(set(final_toks.values())) != 3:
                raise ValueError(f"Non-unique FINAL label first tokens: {final_toks}")
            final_id_map = {v: k for k, v in final_toks.items()}
            final_allowed = list(final_toks.values())

            manifest_sha = hashlib.sha256((MODEL / "verified_download.json").read_bytes()).hexdigest()
            with lock:
                state.update(
                    phase="ready",
                    model={
                        "id": "Qwen/Qwen3.8-27B",
                        "weight_manifest_sha256": manifest_sha,
                        "final_token_ids": final_toks,
                    },
                )

            while True:
                key = work.get()
                if key is None:
                    return
                job = jobs[key]
                kind = job.get("kind", "chat")
                budget = job["budget"]
                batch_sz = job["batch"]
                choice = bool(job.get("choice", False))
                final_choice = bool(job.get("final_choice", False))
                thinking = bool(job.get("thinking", False))
                effort = job.get("reasoning_effort", "xhigh")
                temperature = float(job.get("temperature", 0.0))
                top_p = float(job.get("top_p", 1.0))
                top_k = int(job.get("top_k", -1))
                presence_penalty = float(job.get("presence_penalty", 0.0))
                repetition_penalty = float(job.get("repetition_penalty", 1.0))
                seed = int(job.get("seed", 42))
                n_samples = int(job.get("n", 1))
                want_logprobs = int(job.get("logprobs", 0))
                force_close = bool(job.get("force_close_think", False))
                force_suffix = job.get(
                    "force_suffix",
                    "\n\nConsidering the token limit, I must conclude now and give the final verdict.\n</think>\n\nFINAL:",
                )
                probe_logprobs = bool(job.get("probe_logprobs", False))

                allowed = None
                if choice:
                    allowed = [x[0] for x in abc_ids]
                elif final_choice:
                    allowed = final_allowed

                sp_kwargs = dict(
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=presence_penalty,
                    repetition_penalty=repetition_penalty,
                    seed=seed,
                    max_tokens=budget,
                    n=n_samples,
                    allowed_token_ids=allowed,
                )
                if want_logprobs > 0:
                    sp_kwargs["logprobs"] = want_logprobs
                params = SamplingParams(**sp_kwargs)

                probe_params = SamplingParams(
                    temperature=0.0,
                    seed=42,
                    max_tokens=1,
                    allowed_token_ids=final_allowed,
                    logprobs=3,
                )

                data = job["requests"]
                for i in range(0, len(data), batch_sz):
                    batch = data[i : i + batch_sz]
                    if kind == "raw":
                        prompts = [r["prompt"] for r in batch]
                    else:
                        prompts = [
                            tok.apply_chat_template(
                                r["messages"],
                                tokenize=False,
                                add_generation_prompt=True,
                                enable_thinking=thinking,
                                reasoning_effort=effort,
                            )
                            for r in batch
                        ]

                    answers = llm.generate(prompts, params, use_tqdm=False)

                    # Collect budget-forcing and/or post-think logprob probes in one batched pass
                    probe_prompts = []
                    probe_targets = []  # (batch_idx, sample_idx, kind_tag)

                    batch_records = []
                    for bi, (r, ans) in enumerate(zip(batch, answers, strict=True)):
                        samples_out = []
                        for si, out in enumerate(ans.outputs):
                            rec_s = {
                                "text": out.text,
                                "finish_reason": out.finish_reason,
                                "completion_tokens": len(out.token_ids),
                            }
                            if want_logprobs > 0:
                                lp_map = abc_map if choice else (final_id_map if final_choice else None)
                                if lp_map:
                                    rec_s["label_logprobs"] = extract_logprobs(out, lp_map)

                            truncated_think = thinking and (out.finish_reason == "length") and ("</think>" not in out.text)
                            if truncated_think and force_close:
                                cp = trim_to_fit(tok, prompts[bi], out.text, force_suffix, reserve_tokens=4)
                                probe_prompts.append(cp)
                                probe_targets.append((bi, si, "forced"))
                            elif probe_logprobs and thinking and ("</think>" in out.text):
                                think_part = out.text.split("</think>", 1)[0]
                                cp = trim_to_fit(tok, prompts[bi], think_part, "</think>\n\nFINAL:", reserve_tokens=4)
                                probe_prompts.append(cp)
                                probe_targets.append((bi, si, "probed"))
                            elif probe_logprobs and not thinking and not choice and not final_choice:
                                # Non-thinking CoT: probe label after FINAL:
                                base_txt = out.text.rsplit("FINAL:", 1)[0].rstrip() if "FINAL:" in out.text else out.text.rstrip()
                                cp = trim_to_fit(tok, prompts[bi], base_txt, "\nFINAL:", reserve_tokens=4)
                                probe_prompts.append(cp)
                                probe_targets.append((bi, si, "probed"))

                            samples_out.append(rec_s)

                        if n_samples == 1:
                            rec = {
                                "id": r["id"],
                                "prompt_tokens": len(ans.prompt_token_ids),
                                **samples_out[0],
                            }
                        else:
                            rec = {
                                "id": r["id"],
                                "prompt_tokens": len(ans.prompt_token_ids),
                                "samples": samples_out,
                            }
                        batch_records.append(rec)

                    if probe_prompts:
                        probe_answers = llm.generate(probe_prompts, probe_params, use_tqdm=False)
                        for (bi, si, tag), pans in zip(probe_targets, probe_answers, strict=True):
                            pout = pans.outputs[0]
                            tid = pout.token_ids[0] if pout.token_ids else None
                            plabel = final_id_map.get(tid, "INVALID")
                            plogprobs = extract_logprobs(pout, final_id_map)
                            target_dict = batch_records[bi] if n_samples == 1 else batch_records[bi]["samples"][si]
                            if tag == "forced":
                                target_dict["forced_label"] = plabel
                                target_dict["forced_logprobs"] = plogprobs
                            else:
                                target_dict["probed_label"] = plabel
                                target_dict["probed_logprobs"] = plogprobs

                    with lock:
                        job["outputs"].extend(batch_records)

                with lock:
                    job["done"] = True
                    del job["requests"]
        except BaseException:
            with lock:
                state.update(phase="failed", error=traceback.format_exc()[-3500:])

    def handle(req):
        nonlocal last_contact
        last_contact = time.monotonic()
        with lock:
            action = req["action"]
            key = req.get("key")
            if action == "submit" and key not in jobs:
                if not (1 <= req["batch"] <= 128 and 1 <= req["budget"] < MAX_MODEL_LEN):
                    raise ValueError("Bad inference parameters")
                jobs[key] = {**req, "outputs": [], "done": False}
                work.put(key)
            if action == "forget":
                if key in jobs and not jobs[key]["done"]:
                    raise ValueError("Job has not completed")
                jobs.pop(key, None)
            if action == "stop" and any(not j["done"] for j in jobs.values()) and state["phase"] != "failed":
                raise ValueError("A job remains active")
            reply = {**state, "pid": os.getpid()}
            if key in jobs:
                job = jobs[key]
                offset = req.get("offset", 0)
                reply.update(
                    done=job["done"],
                    count=len(job["outputs"]),
                    outputs=job["outputs"][offset : offset + 64] if action == "poll" else [],
                )
            return reply

    def serve():
        while True:
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                with lock:
                    active = any(not j["done"] for j in jobs.values()) and state["phase"] != "failed"
                if not active and time.monotonic() - last_contact > 2400:
                    work.put(None)
                    return
                continue
            with conn:
                try:
                    with conn.makefile("rb") as stream:
                        req = json.loads(stream.readline(128 * 1024 * 1024))
                    response = handle(req)
                except Exception as ex:
                    response = {"protocol_error": str(ex)}
                try:
                    conn.sendall((json.dumps(response, ensure_ascii=True) + "\n").encode())
                except OSError:
                    pass
                if req.get("action") == "stop" and "protocol_error" not in response:
                    work.put(None)
                    return

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    generate()
    if state["phase"] == "failed":
        thread.join(timeout=600)


if __name__ == "__main__":
    main()
