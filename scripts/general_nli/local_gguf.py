"""Evaluate the pinned original-series 27B GGUF on the public short development panel."""

import argparse
import concurrent.futures
import contextlib
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import secrets
import socket
import statistics
import subprocess
import sys
import threading
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from final_eval import encoded, publish, sha
from score_external import score

RUNTIME = ROOT / "outputs/general_nli/local_runtime"
OUT = ROOT / "outputs/general_nli/local_gguf"
PANEL = ROOT / "outputs/general_nli/public_panel"
EXE = RUNTIME / "bin/llama-server.exe"
MODEL = RUNTIME / "weights/Qwen3.8-27B-UD-Q4_K_M.gguf"
MODEL_SIZE = 16564259744
MODEL_SHA = "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529"
ALIAS = "qwen38-27b-ud-q4-k-m-local"
CANDIDATE = "original-series-27b-ud-q4-k-m-ordinary-json-v1"
LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")
PROMPT = (
    "Read the premise and hypothesis as quoted data. Using only the premise and ordinary "
    "English, decide whether the hypothesis follows (SUPPORTS), its opposite follows "
    "(REFUTES), or the premise leaves both possibilities open (NOT ENOUGH INFO). "
    "Return a JSON object. In reason, give one short sentence justifying the inference. "
    "In label, give the exact classification."
)
SCHEMA = {"type": "object", "properties": {"reason": {"type": "string"},
          "label": {"type": "string", "enum": list(LABELS)}},
          "required": ["reason", "label"], "additionalProperties": False}
SLOTS = 4
FLAGS = ["--alias", ALIAS, "--device", "Vulkan0", "--fit", "on", "--fit-target", "768",
         "--ctx-size", "8192", "--parallel", str(SLOTS), "--threads", "8", "--threads-batch", "12",
         "--no-webui", "--jinja", "--reasoning", "off", "--no-warmup"]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        while block := src.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def payload(row):
    return {"model": ALIAS, "messages": [{"role": "system", "content": PROMPT}, {"role": "user",
            "content": "PREMISE:\n" + row["evidence"] + "\n\nHYPOTHESIS:\n" + row["claim"]}],
            "temperature": 0, "seed": 42, "max_tokens": 96, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}, "response_format": {
                "type": "json_schema", "json_schema": {"name": "nli", "strict": True, "schema": SCHEMA}}}


def parse(reply):
    try:
        choice, = reply["choices"]
        message = choice["message"]
        if reply["model"] != ALIAS or choice["finish_reason"] != "stop" or message.get("reasoning_content"):
            return "INVALID"
        data = json.loads(message["content"])
        if set(data) == {"reason", "label"} and isinstance(data["reason"], str) and data["reason"].strip() and data["label"] in LABELS:
            return data["label"]
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return "INVALID"


def rpc(port, token, method, endpoint, body=None, timeout=900):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, endpoint, body=None if body is None else encoded(body), headers={
                     "Authorization": "Bearer " + token, "Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        return response.status, json.loads(raw) if raw else {}
    finally:
        conn.close()


@contextlib.contextmanager
def exclusive(path):
    """The OS releases this lock if the evaluating process dies."""
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def identity():
    if MODEL.stat().st_size != MODEL_SIZE or digest(MODEL) != MODEL_SHA:
        raise ValueError("Local GGUF size or SHA-256 differs from the pinned weights")
    version = subprocess.run([EXE, "--version"], capture_output=True, text=True, check=True,
                             creationflags=NO_WINDOW)
    devices = subprocess.run([EXE, "--list-devices"], capture_output=True, text=True, check=True,
                             creationflags=NO_WINDOW)
    build = (version.stdout + version.stderr).strip()
    if "13145" not in build:
        raise ValueError("Unexpected llama.cpp build")
    gpu_lines = [line.strip().split(" (")[0] for line in (devices.stdout + devices.stderr).splitlines()
                 if "Vulkan0:" in line]
    if len(gpu_lines) != 1:
        raise ValueError("Expected a Vulkan0 device")
    return {"candidate": CANDIDATE, "model": MODEL.name, "sha256": MODEL_SHA, "size": MODEL_SIZE,
            "quantization": "Unsloth UD-Q4_K_M GGUF", "llama_cpp_build": build, "gpu": gpu_lines[0],
            "request_template": payload({"claim": "{claim}", "evidence": "{evidence}"}),
            "flags": FLAGS, "binary_sha256": {p.name: digest(p) for p in [EXE, *sorted(EXE.parent.glob("*.dll"))]},
            "source_sha256": sha(Path(__file__).read_bytes())}


@contextlib.contextmanager
def server():
    """Only a loopback listener; Windows closes our subprocess job on owner exit."""
    import win32api
    import win32con
    import win32job

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(36)
    session = uuid.uuid4().hex
    folder = OUT / "sessions" / session
    folder.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    env["LLAMA_API_KEY"] = key
    job = win32job.CreateJobObject(None, "")
    info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, info)
    proc = subprocess.Popen([EXE, "-m", MODEL, "--host", "127.0.0.1", "--port", str(port), *FLAGS],
                            cwd=EXE.parent, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            creationflags=NO_WINDOW)
    def capture():
        with (folder / "server.log").open("wb") as f:
            for line in proc.stdout:
                f.write(line.replace(key.encode(), b"[redacted]"))
                f.flush()

    log_thread = threading.Thread(target=capture, daemon=True)
    log_thread.start()
    try:
        handle = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, proc.pid)
        try:
            win32job.AssignProcessToJobObject(job, handle)
        finally:
            handle.Close()
        start = time.monotonic()
        while time.monotonic() - start < 600:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {proc.returncode}; see {folder / 'server.log'}")
            try:
                status, obj = rpc(port, key, "GET", "/health", timeout=3)
            except (OSError, http.client.HTTPException):
                time.sleep(1)
                continue
            if status == 200 and obj.get("status") == "ok":
                break
            time.sleep(1)
        else:
            raise TimeoutError("Local model readiness timed out")
        status, models = rpc(port, key, "GET", "/v1/models", timeout=10)
        if status != 200 or ALIAS not in {r["id"] for r in models["data"]}:
            raise ValueError("Unexpected local model identity")
        publish(folder / "backend.json", encoded({"model_listing": models, "load_seconds": time.monotonic() - start,
                                                 "pid": proc.pid, "flags": FLAGS, "bind": "127.0.0.1"}))
        def generate(req):
            status, reply = rpc(port, key, "POST", "/v1/chat/completions", req)
            if status >= 500:
                raise RuntimeError(f"Local model HTTP {status}")
            return status, reply
        yield session, generate
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        finally:
            job.Close()
            log_thread.join(timeout=5)
            proc.stdout.close()


def process_one(index, row, folder, session, generate):
    path = folder / "receipts" / f"{index:04d}.json"
    marker = folder / "attempts" / path.name
    req = payload(row)
    request_id = sha(encoded(req))
    if path.exists():
        rec = json.loads(path.read_bytes())
        if rec["id"] != row["id"] or rec["request_sha256"] != request_id:
            raise ValueError("Accepted receipt has a different identity")
        return rec
    if marker.exists():
        # No new draw after an interrupted transmission. The missing response
        # is retained as an invalid attempt, with the original session and time.
        rec = json.loads(marker.read_bytes())
        if rec["id"] != row["id"] or rec["request_sha256"] != request_id:
            raise ValueError("Pending receipt has a different identity")
        rec.update(predicted_label="INVALID", error="interrupted_after_attempt_recorded")
        publish(path, encoded(rec))
        return rec
    rec = {"id": row["id"], "request_sha256": request_id, "session": session, "start_unix": time.time()}
    publish(marker, encoded(rec))
    start = time.monotonic()
    status, response = generate(req)
    rec.update(http_status=status, response=response, predicted_label=parse(response) if status == 200 else "INVALID",
               elapsed_seconds=time.monotonic() - start, end_unix=time.time())
    publish(path, encoded(rec))
    if status not in {200, 400, 413, 422}:
        raise RuntimeError(f"Recorded HTTP {status} for item {index}")
    return rec


def evaluate(rows, folder, session, generate, method):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected independent rows with unique IDs")
    publish(folder / "identity.json", encoded({"method": method, "input_sha256": sha(b"".join(encoded(r) for r in rows)),
                                             "items": len(rows)}))
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=SLOTS) as pool:
        for i in range(0, len(rows), SLOTS):
            tasks = [pool.submit(process_one, j, rows[j], folder, session, generate)
                     for j in range(i, min(i + SLOTS, len(rows)))]
            records.extend(task.result() for task in tasks)
            print(f"{folder.name}: {len(records)}/{len(rows)}", flush=True)
    publish(folder / "predictions.jsonl", b"".join(encoded({"id": r["id"], "predicted_label": r["predicted_label"]})
                                                  for r in records))
    return records


def performance(records):
    intervals, rates = {}, []
    generated = prompt_tokens = 0
    for rec in records:
        if "end_unix" not in rec:
            continue
        spans = intervals.setdefault(rec["session"], [])
        spans.append((rec["start_unix"], rec["end_unix"]))
        response = rec["response"]
        usage = response.get("usage", {})
        generated += usage.get("completion_tokens", 0)
        prompt_tokens += usage.get("prompt_tokens", 0)
        rate = response.get("timings", {}).get("predicted_per_second")
        if rate is not None and math.isfinite(rate):
            rates.append(rate)
    seconds = sum(max(b for a, b in spans) - min(a for a, b in spans) for spans in intervals.values())
    return {"measured_responses": sum(map(len, intervals.values())), "prompt_tokens": prompt_tokens,
            "completion_tokens": generated, "panel_wall_seconds_excluding_model_load": seconds,
            "aggregate_completion_tokens_per_second": generated / seconds if seconds else None,
            "median_server_decode_tokens_per_second": statistics.median(rates) if rates else None}


SMOKE = [
    {"id": "s1", "claim": "The display has four tiles.", "evidence": "The display has exactly four tiles."},
    {"id": "s2", "claim": "The drawer is open.", "evidence": "The drawer is shut."},
    {"id": "s3", "claim": "The meeting starts on Tuesday.", "evidence": "The meeting takes place in a library."},
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "public-dev"])
    args = parser.parse_args()
    with exclusive(OUT / "runtime.lock"):
        method = identity()
        publish(OUT / "method.json", encoded(method))
        with server() as (session, generate):
            smoke = evaluate(SMOKE, OUT / "smoke", session, generate, method)
            publish(OUT / "smoke/check.json", encoded({
                "expected": list(LABELS), "predicted": [r["predicted_label"] for r in smoke],
                "correct": sum(r["predicted_label"] == label for r, label in zip(smoke, LABELS))}))
            if any("response" not in r or r["predicted_label"] == "INVALID" for r in smoke):
                raise RuntimeError("Synthetic model check returned invalid output")
            if args.stage == "public-dev":
                checksums = json.loads((PANEL / "manifest.json").read_bytes())["output_sha256"]
                inputs = (PANEL / "dev_input.jsonl").read_bytes()
                if sha(inputs) != checksums["dev_input.jsonl"]:
                    raise ValueError("Public development inputs differ from their frozen manifest")
                rows = list(map(json.loads, inputs.splitlines()))
                if len(rows) != 144 or any(set(r) != {"id", "evidence", "claim"} for r in rows):
                    raise ValueError("Expected the blinded public 144-item development panel")
                dest = OUT / "public-dev"
                records = evaluate(rows, dest, session, generate, method)
                if digest(PANEL / "dev_gold.jsonl") != checksums["dev_gold.jsonl"]:
                    raise ValueError("Public development answers differ from their frozen manifest")
                report = score(PANEL / "dev_gold.jsonl", dest / "predictions.jsonl")
                report["performance"] = performance(records)
                publish(dest / "report.json", encoded(report))
                print(json.dumps({"metrics": report["metrics"], "performance": report["performance"]}), flush=True)


if __name__ == "__main__":
    main()
