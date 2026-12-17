"""Transient, local-only Linux IPC for NPU inference. All job state lives in memory."""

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


def main():
    # A random abstract Unix socket name is passed over pinned SSH. There is no
    # filesystem socket or network listener. Last-reader disconnects do not end jobs.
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
            llm = LLM(model=str(MODEL), tokenizer=str(MODEL), dtype="bfloat16", tensor_parallel_size=1,
                      max_model_len=6144, max_num_seqs=24, max_num_batched_tokens=6144, enforce_eager=True,
                      gpu_memory_utilization=.92, limit_mm_per_prompt={"image":0,"video":0}, seed=42)
            letters = [tok.encode(letter, add_special_tokens=False) for letter in "ABC"]
            if any(len(ids)!=1 for ids in letters):
                raise ValueError("Choice tokens are not atomic")
            with lock:
                state.update(phase="ready",model={"id":"Qwen/Qwen3.8-27B","weight_manifest_sha256":
                             hashlib.sha256((MODEL/"verified_download.json").read_bytes()).hexdigest()})
            while True:
                key = work.get()
                if key is None:
                    return
                job = jobs[key]
                params = SamplingParams(temperature=0, seed=42, max_tokens=job["budget"],
                     allowed_token_ids=[x[0] for x in letters] if job["choice"] else None)
                data = job["requests"]
                for i in range(0,len(data),job["batch"]):
                    batch = data[i:i+job["batch"]]
                    prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=job["thinking"]) for r in batch]
                    answers = llm.generate(prompts, params, use_tqdm=False)
                    output = [{"id":r["id"], "text":ans.outputs[0].text, "finish_reason":ans.outputs[0].finish_reason,
                               "prompt_tokens":len(ans.prompt_token_ids), "completion_tokens":len(ans.outputs[0].token_ids)}
                              for r,ans in zip(batch,answers,strict=True)]
                    with lock:
                        job["outputs"].extend(output)
                with lock:
                    job["done"] = True
                    del job["requests"]
        except BaseException:
            with lock:
                state.update(phase="failed",error=traceback.format_exc()[-3500:])

    def handle(req):
        nonlocal last_contact
        last_contact = time.monotonic()
        with lock:
            action = req["action"]
            key = req.get("key")
            if action == "submit" and key not in jobs:
                if not (1 <= req["batch"] <= 128 and 1 <= req["budget"] < 6144):
                    raise ValueError("Bad inference parameters")
                jobs[key] = {**req, "outputs":[], "done":False}
                work.put(key)
            if action == "forget":
                if key in jobs and not jobs[key]["done"]:
                    raise ValueError("Job has not completed")
                jobs.pop(key,None)
            if action == "stop" and any(not j["done"] for j in jobs.values()) and state["phase"] != "failed":
                raise ValueError("A job remains active")
            reply = {**state, "pid":os.getpid()}
            if key in jobs:
                job=jobs[key]
                offset=req.get("offset",0)
                reply.update(done=job["done"],count=len(job["outputs"]),
                             outputs=job["outputs"][offset:offset+64] if action=="poll" else [])
            return reply

    # vLLM's main process installs signal handlers. Keep initialization/inference
    # on the main thread; the lightweight IPC thread serves fast status calls.
    def serve():
        while True:
            try:
                conn,_=listener.accept()
            except TimeoutError:
                with lock:
                    active=any(not j["done"] for j in jobs.values()) and state["phase"]!="failed"
                if not active and time.monotonic()-last_contact>1800:
                    work.put(None)
                    return
                continue
            with conn:
                try:
                    with conn.makefile("rb") as stream:
                        req=json.loads(stream.readline(128*1024*1024))
                    response=handle(req)
                except Exception as ex:
                    response={"protocol_error":str(ex)}
                try:
                    conn.sendall((json.dumps(response,ensure_ascii=True)+"\n").encode())
                except OSError:
                    pass
                if req.get("action")=="stop" and "protocol_error" not in response:
                    work.put(None)
                    return
    thread=threading.Thread(target=serve,daemon=True)
    thread.start()
    generate()
    if state["phase"]=="failed":
        thread.join(timeout=600)


if __name__=="__main__":
    main()
