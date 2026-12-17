"""Multi-NPU resumable inference engine and evaluation helpers for generalization research.

Uses a single persistent SSH connection (via resident_judge.retry_rpc) to drive up to 6
Ascend 910B3 NPUs concurrently with zero sshd handshake contention, atomic per-block
checkpointing, and strict idle-device verification.
"""

import base64
from collections import Counter
import json
import math
from pathlib import Path
import re
import secrets
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/general_nli"), str(ROOT / "scripts/generalization")]

from ab_factcheck.common import LABELS
from context_budget import ContextOverflow, merge_window_labels, split_evidence
from final_eval import encoded, publish, sha
from study import INVALID, OUT as GEN_OUT, index, lines, metrics, read, save, subset

RES_OUT = ROOT / "outputs/research"
RES_REP = ROOT / "results/research"
WORKER_SRC = Path(__file__).resolve().parent / "worker.py"
WORKERS_DIR = RES_OUT / "workers"
MAX_MODEL_LEN = 6144
REMOTE_PYTHON = "/root/ab_finetune27b_20261030/venv/bin/python"
MODEL_MANIFEST_SHA256 = "9956bbc4593869ca74d607bfcd31335760aa1950cb6f297f33ea3f0b1537f096"


def _extract_think(record):
    if record["finish_reason"] != "stop":
        return INVALID
    answer = record["text"].rsplit("</think>", 1)[-1].strip()
    last = answer.splitlines()[-1].strip().replace("*", "").replace("`", "") if answer else ""
    match = re.fullmatch(r"FINAL\s*:\s*(SUPPORTS|REFUTES|NOT ENOUGH INFO)[.!]?", last, re.I)
    if match:
        return match[1].upper()
    return answer.upper() if answer.upper() in LABELS else INVALID


def panel_dir(name):
    if (RES_OUT / "panels" / name / "input.jsonl").exists():
        return RES_OUT / "panels" / name
    if (GEN_OUT / "panels" / name / "input.jsonl").exists():
        return GEN_OUT / "panels" / name
    raise ValueError(f"Unknown panel: {name}")


def load_panel(name):
    folder = panel_dir(name)
    rows = index(lines(folder / "input.jsonl"))
    gold = index(lines(folder / "gold.jsonl")) if (folder / "gold.jsonl").exists() else None
    return rows, gold


def get_free_devices():
    """Return set of currently idle NPU device IDs via a single SSH check."""
    from ssh_transport import connect

    with connect() as ssh:
        _, out, _ = ssh.exec_command(
            "source /usr/local/Ascend/cann/set_env.sh >/dev/null && npu-smi info", timeout=30
        )
        rows = out.read().decode("utf-8", errors="replace").splitlines()
    free = set()
    for i, line in enumerate(rows[:-1]):
        m = re.match(r"\|\s*(\d+)\s+910\w+", line)
        if m and "OK" in line:
            dev = int(m.group(1))
            info = rows[i + 1].split("|")
            match = re.search(r"(\d+)\s*/\s*(\d+)\s*$", info[-2])
            if match and int(match[1]) <= 4500 and int(match[2]) >= 64000 and re.match(r"\s*0\s", info[-2]):
                free.add(dev)
    return free


def ensure_workers(devices):
    """Ensure resident workers are running and ready on all requested devices (parallel model load)."""
    import resident_judge as rj
    from ssh_transport import connect

    source = WORKER_SRC.read_bytes()
    src_hash = sha(source)
    WORKERS_DIR.mkdir(parents=True, exist_ok=True)
    addresses = {}
    to_launch = []

    for dev in devices:
        sf = WORKERS_DIR / f"card{dev}.json"
        if sf.exists():
            info = read(sf)
            if info.get("source") == src_hash and info.get("device") == dev:
                st = rj.retry_rpc(info["address"], {"action": "status"})
                if not st.get("missing") and st.get("phase") != "failed":
                    addresses[dev] = info["address"]
                    continue
            else:
                st = rj.retry_rpc(info["address"], {"action": "status"})
                if not st.get("missing"):
                    try:
                        rj.retry_rpc(info["address"], {"action": "stop"})
                    except Exception:
                        pass
        to_launch.append(dev)

    if to_launch:
        free = get_free_devices()
        busy = [d for d in to_launch if d not in free]
        if busy:
            raise RuntimeError(f"Requested NPU device(s) {busy} are in use (free={sorted(free)}). Aborting.")

        vendor = "/root/ascend/lib/python3.12/site-packages/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
        bootstrap = (
            "import base64;exec(compile(base64.b64decode("
            + repr(base64.b64encode(source).decode())
            + "),'<research_worker>','exec'))"
        )
        # Launch all missing workers in a single SSH session (staggered by 1s inside shell)
        launch_cmds = [
            "set -e",
            "source /usr/local/Ascend/cann/set_env.sh >/dev/null",
            f"export ASCEND_CUSTOM_OPP_PATH={vendor}:$ASCEND_CUSTOM_OPP_PATH LD_LIBRARY_PATH={vendor}/op_api/lib:$LD_LIBRARY_PATH",
            "export PYTHONPATH=/root/ascend/vllm-qwen38:/root/ascend/vllm-ascend-qwen38:$PYTHONPATH "
            "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn",
        ]
        for dev in to_launch:
            addr = "ab-research-" + src_hash[:8] + "-" + secrets.token_hex(12)
            (WORKERS_DIR / f"card{dev}.json").write_bytes(
                encoded({"address": addr, "source": src_hash, "device": dev})
            )
            addresses[dev] = addr
            launch_cmds.append(
                f"ASCEND_RT_VISIBLE_DEVICES={dev} nohup setsid {REMOTE_PYTHON} -u -c "
                f"{shlex.quote(bootstrap)} {shlex.quote(addr)} </dev/null >/dev/null 2>&1 &"
            )
            launch_cmds.append("sleep 1")
        full_cmd = "\n".join(launch_cmds)
        with connect() as ssh:
            _, out, err = ssh.exec_command(full_cmd, timeout=45)
            rc = out.channel.recv_exit_status()
            if rc != 0:
                raise RuntimeError(f"Worker launch command exited with {rc}: {err.read().decode('utf-8','replace')}")
        print(f"Launched workers on cards {to_launch}; waiting for model load...", flush=True)

    # Wait until ALL workers report phase=='ready' (models load in parallel on server!)
    pending = set(devices)
    t0 = time.monotonic()
    while pending:
        if time.monotonic() - t0 > 240:
            raise RuntimeError(f"Timed out waiting for worker(s) on cards {sorted(pending)} to become ready")
        for dev in sorted(list(pending)):
            st = rj.retry_rpc(addresses[dev], {"action": "status"})
            if st.get("missing"):
                if time.monotonic() - t0 > 90:
                    raise RuntimeError(f"Worker on card {dev} did not open IPC socket within 90s")
                continue
            if st.get("phase") == "failed":
                raise RuntimeError(f"Worker card {dev} failed: {st.get('error')}")
            if st.get("phase") == "ready":
                if st["model"]["weight_manifest_sha256"] != MODEL_MANIFEST_SHA256:
                    raise ValueError(f"Model weight manifest mismatch on card {dev}!")
                pending.remove(dev)
                print(f"Card {dev} ready (pid={st.get('pid')}, elapsed={time.monotonic()-t0:.0f}s)", flush=True)
        if pending:
            time.sleep(5)
    return addresses


def stop_workers(devices=None):
    import resident_judge as rj

    if not WORKERS_DIR.exists():
        return
    for p in sorted(WORKERS_DIR.glob("card*.json")):
        info = read(p)
        if devices is not None and info.get("device") not in devices:
            continue
        try:
            st = rj.retry_rpc(info["address"], {"action": "status"})
            if not st.get("missing"):
                rj.retry_rpc(info["address"], {"action": "stop"})
                print(f"Stopped worker on card {info['device']} (pid={st.get('pid')})", flush=True)
        except Exception as exc:
            print(f"Stop card {info.get('device')}: {exc}", flush=True)
        p.unlink(missing_ok=True)


def prompt_size_fn(tok, build_messages, *, thinking=False, effort="xhigh"):
    def count(claim, evidence):
        rendered = tok.apply_chat_template(
            build_messages(claim, evidence),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
            reasoning_effort=effort,
        )
        return len(tok.encode(rendered, add_special_tokens=True))

    return count


def extract_label(record, *, choice=False, final_choice=False, use_forced=True, use_probed=False):
    if choice:
        return {"A": "SUPPORTS", "B": "REFUTES", "C": "NOT ENOUGH INFO"}.get(record["text"].strip(), INVALID)
    if final_choice:
        t = record["text"].strip().upper()
        if t.startswith("SUPPORT"):
            return "SUPPORTS"
        if t.startswith("REF"):
            return "REFUTES"
        if t.startswith("NOT"):
            return "NOT ENOUGH INFO"
        return INVALID
    if use_probed and record.get("probed_label") in LABELS:
        return record["probed_label"]
    lbl = _extract_think(record)
    if lbl != INVALID:
        return lbl
    if use_forced and record.get("forced_label") in LABELS:
        return record["forced_label"]
    if record.get("probed_label") in LABELS:
        return record["probed_label"]
    return INVALID


def probs_from_logprobs(lp_dict):
    if not lp_dict or not any(k in lp_dict for k in LABELS):
        return None
    present = {k: float(lp_dict[k]) for k in LABELS if k in lp_dict and math.isfinite(lp_dict[k])}
    if not present:
        return None
    m = max(present.values())
    exps = {k: math.exp(present[k] - m) if k in present else 0.0 for k in LABELS}
    z = sum(exps.values())
    return {k: exps[k] / z for k in LABELS}


def _dispatch_blocks_parallel(blocks, job_spec, devices, out_dir):
    """Run all pending blocks across `devices` concurrently using one multiplexed SSH transport."""
    import resident_judge as rj

    # Identify pending blocks
    pending_queue = []
    for bi, reqs in enumerate(blocks):
        bdir = out_dir / f"block-{bi:04d}"
        if (bdir / "done.json").exists():
            recs = list(lines(bdir / "records.jsonl"))
            if [r["id"] for r in recs] == [r["id"] for r in reqs]:
                continue
            raise ValueError(f"Corrupt cached block {bdir}")
        pending_queue.append((bi, reqs, bdir))

    if not pending_queue:
        return

    use_devices = list(devices[: len(pending_queue)])
    addresses = ensure_workers(use_devices)
    worker_sha = sha(WORKER_SRC.read_bytes())

    # Dynamic work-stealing queue: each card takes the next pending block as soon as it finishes one!
    active = {}  # dev -> state dict
    q_idx = 0

    def assign(dev):
        nonlocal q_idx
        while q_idx < len(pending_queue):
            bi, reqs, bdir = pending_queue[q_idx]
            q_idx += 1
            job = {**job_spec, "requests": reqs}
            key = sha(encoded(job))
            publish(
                bdir / "identity.json",
                encoded({"key": key, "worker": worker_sha, "spec": job_spec}),
            )
            recs = rj.saved_records(reqs, bdir)
            if len(recs) == len(reqs):
                save(bdir / "records.jsonl", recs)
                publish(bdir / "done.json", encoded({"n": len(recs), "seconds": 0.0, "device": dev}))
                continue
            start = rj.submit_remaining(addresses[dev], job, key, bdir, len(recs))
            active[dev] = {
                "bi": bi,
                "reqs": reqs,
                "bdir": bdir,
                "key": key,
                "recs": recs,
                "start": start,
                "t0": time.monotonic(),
            }
            return

    for dev in use_devices:
        assign(dev)

    while active:
        any_progress = False
        for dev in sorted(list(active.keys())):
            st = active[dev]
            status = rj.retry_rpc(
                addresses[dev], {"action": "poll", "key": st["key"], "offset": len(st["recs"]) - st["start"]}
            )
            if status.get("missing"):
                raise RuntimeError(f"Worker on card {dev} disappeared mid-job.")
            if status.get("phase") == "failed":
                raise RuntimeError(f"Worker card {dev} failed: {status.get('error')}")
            if "count" not in status:
                st["start"] = rj.submit_remaining(
                    addresses[dev],
                    {**job_spec, "requests": st["reqs"]},
                    st["key"],
                    st["bdir"],
                    len(st["recs"]),
                )
                continue
            new = status["outputs"]
            if new:
                any_progress = True
                if status["model"]["weight_manifest_sha256"] != MODEL_MANIFEST_SHA256:
                    raise ValueError("Model mismatch")
                offset = len(st["recs"])
                if [r["id"] for r in new] != [r["id"] for r in st["reqs"][offset : offset + len(new)]]:
                    raise ValueError("Response order mismatch")
                publish(st["bdir"] / "receipts" / f"{offset:06d}.json", encoded(new))
                st["recs"].extend(new)
                print(
                    f"[card {dev}] {out_dir.name}/block-{st['bi']:04d}: {len(st['recs'])}/{len(st['reqs'])}",
                    flush=True,
                )
                if len(st["recs"]) == len(st["reqs"]):
                    rj.retry_rpc(addresses[dev], {"action": "forget", "key": st["key"]})
                    save(st["bdir"] / "records.jsonl", st["recs"])
                    publish(
                        st["bdir"] / "done.json",
                        encoded({"n": len(st["recs"]), "seconds": round(time.monotonic() - st["t0"], 2), "device": dev}),
                    )
                    del active[dev]
                    assign(dev)
            elif status["done"]:
                raise ValueError(f"Incomplete batch on card {dev} block {st['bi']}")
        if active and not any_progress:
            time.sleep(4)


def run_chat_job(rows_list, build_messages, spec, devices, out_dir, block_size=64):
    """Run a chat-templated job across `devices` with windowing, parity checks, and resume."""
    from budgeted_judge import TOKENIZER_DIR, load_tokenizer

    out_dir = Path(out_dir)
    if (out_dir / "records.jsonl").exists() and (out_dir / "routing.json").exists():
        recs = index(lines(out_dir / "records.jsonl"))
        routing = read(out_dir / "routing.json")
        expected_ids = [r["id"] for r in rows_list]
        if set(routing.keys()) == set(expected_ids):
            return recs, routing

    tok, tok_ident = load_tokenizer(TOKENIZER_DIR)
    thinking = bool(spec.get("thinking", False))
    effort = spec.get("reasoning_effort", "xhigh")
    budget = int(spec["budget"])
    reserve = budget + (64 if spec.get("force_close_think") or spec.get("probe_logprobs") else 0)
    size_fn = prompt_size_fn(tok, build_messages, thinking=thinking, effort=effort)

    requests_all, routing, expected_prompt_tokens = [], {}, {}
    ordered = sorted(rows_list, key=lambda r: r["id"])
    for row in ordered:
        ids = routing[row["id"]] = []
        try:
            windows = split_evidence(
                row["claim"],
                row["evidence"],
                prompt_size=size_fn,
                context_limit=MAX_MODEL_LEN,
                output_reserve=reserve,
                overlap_chars=160,
            )
        except ContextOverflow:
            continue
        for j, w in enumerate(windows):
            wid = f"{row['id']}_{j}"
            requests_all.append({"id": wid, "messages": build_messages(w.claim, w.evidence)})
            ids.append(wid)
            expected_prompt_tokens[wid] = w.prompt_size

    job_spec = {
        "kind": "chat",
        "budget": budget,
        "batch": int(spec.get("batch", 64)),
        "choice": bool(spec.get("choice", False)),
        "final_choice": bool(spec.get("final_choice", False)),
        "thinking": thinking,
        "reasoning_effort": effort,
        "temperature": float(spec.get("temperature", 0.0)),
        "top_p": float(spec.get("top_p", 1.0)),
        "top_k": int(spec.get("top_k", -1)),
        "presence_penalty": float(spec.get("presence_penalty", 0.0)),
        "repetition_penalty": float(spec.get("repetition_penalty", 1.0)),
        "seed": int(spec.get("seed", 42)),
        "n": int(spec.get("n", 1)),
        "logprobs": int(spec.get("logprobs", 0)),
        "force_close_think": bool(spec.get("force_close_think", False)),
        "probe_logprobs": bool(spec.get("probe_logprobs", False)),
    }
    if "force_suffix" in spec:
        job_spec["force_suffix"] = spec["force_suffix"]

    publish(out_dir / "spec.json", encoded({"spec": job_spec, "tokenizer": tok_ident, "n_items": len(ordered)}))
    blocks = [requests_all[i : i + block_size] for i in range(0, len(requests_all), block_size)]
    _dispatch_blocks_parallel(blocks, job_spec, devices, out_dir)

    all_recs = []
    for bi in range(len(blocks)):
        all_recs.extend(lines(out_dir / f"block-{bi:04d}" / "records.jsonl"))

    parity_warnings = 0
    for r in all_recs:
        diff = abs(expected_prompt_tokens[r["id"]] - r["prompt_tokens"])
        if diff > 16:
            raise ValueError(
                f"Tokenizer parity mismatch on {r['id']}: local={expected_prompt_tokens[r['id']]} remote={r['prompt_tokens']}"
            )
        if diff > 0:
            parity_warnings += 1
    if parity_warnings:
        print(f"Note: {parity_warnings} minor (<=16 tok) non-ASCII tokenizer diffs in {out_dir.name}", flush=True)

    save(out_dir / "records.jsonl", all_recs)
    publish(out_dir / "routing.json", encoded(routing))
    return index(all_recs), routing


def run_raw_job(raw_requests, spec, devices, out_dir, block_size=64):
    """Run raw-prompt continuations across `devices` concurrently."""
    out_dir = Path(out_dir)
    ordered = sorted(raw_requests, key=lambda r: r["id"])
    if (out_dir / "records.jsonl").exists():
        recs = index(lines(out_dir / "records.jsonl"))
        if set(recs.keys()) == {r["id"] for r in ordered}:
            return recs

    job_spec = {
        "kind": "raw",
        "budget": int(spec.get("budget", 1)),
        "batch": int(spec.get("batch", 64)),
        "choice": bool(spec.get("choice", False)),
        "final_choice": bool(spec.get("final_choice", True)),
        "thinking": False,
        "temperature": float(spec.get("temperature", 0.0)),
        "top_p": float(spec.get("top_p", 1.0)),
        "top_k": int(spec.get("top_k", -1)),
        "seed": int(spec.get("seed", 42)),
        "n": int(spec.get("n", 1)),
        "logprobs": int(spec.get("logprobs", 3)),
    }
    publish(out_dir / "spec.json", encoded({"spec": job_spec, "n_items": len(ordered)}))
    blocks = [ordered[i : i + block_size] for i in range(0, len(ordered), block_size)]
    _dispatch_blocks_parallel(blocks, job_spec, devices, out_dir)

    all_recs = []
    for bi in range(len(blocks)):
        all_recs.extend(lines(out_dir / f"block-{bi:04d}" / "records.jsonl"))
    save(out_dir / "records.jsonl", all_recs)
    return index(all_recs)


def predictions_from_records(recs, routing, *, choice=False, final_choice=False, use_forced=True, use_probed=False):
    preds = {}
    for item_id, wids in routing.items():
        if not wids:
            preds[item_id] = INVALID
            continue
        wlabels = [
            extract_label(recs[wid], choice=choice, final_choice=final_choice, use_forced=use_forced, use_probed=use_probed)
            for wid in wids
        ]
        preds[item_id] = merge_window_labels(wlabels, expected_windows=len(wids))
    return preds


def score_panel(gold_map, preds):
    y = {k: g["label"] for k, g in gold_map.items()}
    res = {"overall": metrics(y, preds)}
    sources = sorted({g["source"] for g in gold_map.values()})
    if len(sources) > 1:
        for s in sources:
            res[s] = subset(y, preds, [k for k, g in gold_map.items() if g["source"] == s])
        res["mean_source_macro_f1"] = sum(res[s]["macro_f1"] for s in sources) / len(sources)
    return res


def format_score_line(tag, score_dict):
    ov = score_dict["overall"]
    recs = {k[:3]: round(ov["classes"][k]["recall"] or 0.0, 3) for k in LABELS}
    parts = [
        f"{tag:<32}",
        f"acc={ov['accuracy']:.4f} ({ov['correct']}/{ov['n']})",
        f"f1={ov['macro_f1']:.4f}",
        f"inv={ov['invalid']}",
        f"rec={recs}",
    ]
    if "mean_source_macro_f1" in score_dict:
        src_str = {
            k: round(v["macro_f1"], 4)
            for k, v in score_dict.items()
            if k not in ("overall", "mean_source_macro_f1")
        }
        parts.append(f"src_mean_f1={score_dict['mean_source_macro_f1']:.4f} {src_str}")
    return " | ".join(parts)
