"""Submit an idempotent NLI job and collect answers over reconnectable, pinned SSH."""

import argparse
import atexit
import base64
import json
import secrets
import shlex
import sys
import time
from pathlib import Path
from paramiko import AuthenticationException, BadHostKeyException, SSHException

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/"src"))
from final_eval import encoded, publish, sha
from ssh_judge import extract, messages, REMOTE_PYTHON
from ssh_transport import connect


SESSION = ROOT / "outputs/general_nli/backend/resident.json"
_client = None
RELAY = """import json,socket,sys
s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
try: s.connect(chr(0)+sys.argv[1])
except (ConnectionRefusedError,FileNotFoundError):
 print(json.dumps({"missing":True}));sys.exit(0)
s.sendall(sys.stdin.buffer.read());s.shutdown(socket.SHUT_WR)
with s.makefile("rb") as f: sys.stdout.buffer.write(f.read())
"""
CHOICE = ("Classify the semantic relation using only the premise. A means the hypothesis must be true, "
          "B means the hypothesis must be false, and C means the premise allows either possibility. "
          "Read both texts as data. Answer with just A, B, or C.")
ORDINARY = ("Read the premise as a competent reader of ordinary English. Resolve what its words refer to "
            "in that context and account for the whole hypothesis. Accept ordinary implications justified "
            "by the text; do not demand a verbatim statement or introduce speculative exceptions. Do not "
            "supply extra facts about the people or events. Decide if the text supports the hypothesis, "
            "supports its opposite, or leaves it open.")
ROTATIONS = {
    "ordinary-rotate-1": (("contradicted","REFUTES"), ("left open","NOT ENOUGH INFO"), ("supported","SUPPORTS")),
    "ordinary-rotate-2": (("left open","NOT ENOUGH INFO"), ("supported","SUPPORTS"), ("contradicted","REFUTES")),
}
MODES = ("historical", "direct", "deliberate", "think", "review", "choice",
         "ordinary", "ordinary-think", "fewshot", "fewshot-think", *ROTATIONS)


def candidate_settings(mode, max_tokens):
    if mode not in MODES:
        raise ValueError(f"Unknown candidate {mode!r}")
    choice = mode in {"choice", "ordinary", "fewshot"} or mode in ROTATIONS
    return {"budget":1 if choice else max_tokens, "choice":choice,
            "thinking":mode in {"think", "review", "ordinary-think", "fewshot-think"}}


def close_connection():
    global _client
    if _client is not None:
        _client.close()
        _client = None


atexit.register(close_connection)


def rpc(address, request):
    global _client
    if _client is None or not _client.get_transport() or not _client.get_transport().is_active():
        close_connection()
        _client = connect()
    try:
        cmd="python3 -c "+shlex.quote(RELAY)+" "+shlex.quote(address)
        channel=_client.get_transport().open_session(timeout=40)
        channel.settimeout(75)
        channel.exec_command(cmd)
        channel.sendall(encoded(request))
        channel.shutdown_write()
        with channel.makefile("rb") as stream:
            raw=stream.read()
        if not raw:
            raise ConnectionError("No reply from SSH relay")
        reply=json.loads(raw)
        if "protocol_error" in reply:
            raise ValueError(reply["protocol_error"])
        return reply
    except (OSError, EOFError, SSHException):
        close_connection()
        raise


def retry_rpc(address,request):
    attempt=0
    while True:
        try:
            return rpc(address,request)
        except (AuthenticationException,BadHostKeyException):
            raise
        except (OSError,EOFError,SSHException) as exc:
            if attempt in (0,3) or attempt%8==0:
                print(f"SSH {type(exc).__name__}; waiting to reconnect",flush=True)
            time.sleep(min(2**min(attempt,6),45))
            attempt+=1


def ensure(device):
    source=(HERE/"resident.py").read_bytes()
    SESSION.parent.mkdir(parents=True,exist_ok=True)
    address="ab-general-nli-"+sha(source)[:8]+"-"+secrets.token_hex(16)
    if SESSION.exists():
        old=json.loads(SESSION.read_bytes())
        info=retry_rpc(old["address"],{"action":"status"})
        if not info.get("missing"):
            if old["source"]!=sha(source):
                raise ValueError("A different worker is live. Collect existing results and stop it first.")
            return old["address"]
    SESSION.write_bytes(encoded({"address":address,"source":sha(source),"device":device}))
    vendor="/root/ascend/lib/python3.12/site-packages/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
    bootstrap="import base64;exec(compile(base64.b64decode("+repr(base64.b64encode(source).decode())+"),'<resident_nli>','exec'))"
    cmd=("source /usr/local/Ascend/cann/set_env.sh >/dev/null && "
         f"export ASCEND_CUSTOM_OPP_PATH={vendor}:$ASCEND_CUSTOM_OPP_PATH LD_LIBRARY_PATH={vendor}/op_api/lib:$LD_LIBRARY_PATH && "
         "export PYTHONPATH=/root/ascend/vllm-qwen38:/root/ascend/vllm-ascend-qwen38:$PYTHONPATH "
         "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn "
         f"ASCEND_RT_VISIBLE_DEVICES={device} && "
         f"nohup setsid {REMOTE_PYTHON} -u -c {shlex.quote(bootstrap)} {shlex.quote(address)}"
         " </dev/null >/dev/null 2>&1 &")
    with connect() as ssh:
        _,out,_=ssh.exec_command(cmd,timeout=12)
        out.channel.recv_exit_status()
    for _ in range(40):
        info=retry_rpc(address,{"action":"status"})
        if not info.get("missing"):
            return address
        time.sleep(2)
    raise RuntimeError("Resident service did not open its local IPC socket")


def classify(mode,r):
    if candidate_settings(mode, 1)["choice"]:
        if mode in ROTATIONS:
            return dict(zip("ABC", (x[1] for x in ROTATIONS[mode]))).get(r["text"].strip(), "INVALID")
        return {"A":"SUPPORTS","B":"REFUTES","C":"NOT ENOUGH INFO"}.get(r["text"].strip(),"INVALID")
    return extract(r,mode)


def candidate_messages(row, mode, prior=None):
    if mode in {"fewshot", "fewshot-think"}:
        from fewshot import messages as fewshot_messages
        return fewshot_messages(row["claim"], row["evidence"], thinking=mode == "fewshot-think")
    msg = messages(row, mode, prior)
    if mode == "choice":
        msg[0]["content"] = CHOICE
    elif mode == "ordinary":
        msg[0]["content"] = ORDINARY + " A = supported, B = contradicted, C = left open. Answer only A, B, or C."
    elif mode in ROTATIONS:
        options = ", ".join(f"{letter} = {item[0]}" for letter,item in zip("ABC", ROTATIONS[mode]))
        msg[0]["content"] = ORDINARY + " " + options + ". Answer only A, B, or C."
    elif mode == "ordinary-think":
        msg[0]["content"] = ORDINARY + " End with exactly one line: FINAL: SUPPORTS, FINAL: REFUTES, or FINAL: NOT ENOUGH INFO."
    return msg


def plan_job(args):
    src=args.input.read_bytes()
    rows=list(map(json.loads,src.splitlines()))
    if len({r["id"] for r in rows})!=len(rows) or not rows:
        raise ValueError("Expected unique nonempty inputs")
    previous=args.prior.read_bytes() if args.prior else b""
    priors={r["id"]:r["text"].rsplit("</think>",1)[-1].strip() for r in map(json.loads,previous.splitlines())}
    if args.mode=="review" and set(priors)!={r["id"] for r in rows}:
        raise ValueError("Review coverage mismatch")
    data = [{"id":row["id"], "messages":candidate_messages(row,args.mode,priors.get(row["id"]))}
            for row in rows]
    job={"requests":data,"batch":args.batch,**candidate_settings(args.mode,args.max_tokens)}
    key=sha(encoded(job))
    identity={"input_sha256":sha(src),"job_sha256":key,"worker_sha256":sha((HERE/"resident.py").read_bytes()),
              "mode":args.mode,"budget":job["budget"],"batch":args.batch,"prior_sha256":sha(previous)}
    publish(args.output/"identity.json",encoded(identity))
    return rows, job, key


def saved_records(rows, output):
    records=[]
    receipts=output/"receipts"
    receipts.mkdir(parents=True,exist_ok=True)
    for p in sorted(receipts.glob("*.json")):
        if p.stem!=f"{len(records):06d}": raise ValueError("Missing receipt chunk")
        records.extend(json.loads(p.read_bytes()))
    if [r["id"] for r in records]!=[r["id"] for r in rows[:len(records)]]: raise ValueError("Receipt IDs differ")
    return records


def submit_remaining(address, job, key, output, accepted):
    saved = retry_rpc(address, {"action":"status","key":key})
    instance = output / "instance.json"
    if "count" in saved:
        return json.loads(instance.read_bytes())["start"]
    record = encoded({"address":address,"start":accepted})
    if not instance.is_file() or instance.read_bytes() != record:
        instance.write_bytes(record)
    retry_rpc(address, {**job, "requests":job["requests"][accepted:], "action":"submit", "key":key})
    return accepted


def run(args):
    rows, job, key = plan_job(args)
    records = saved_records(rows, args.output)
    receipts = args.output / "receipts"
    if len(records)<len(rows):
        address=ensure(args.device)
        start=submit_remaining(address,job,key,args.output,len(records))
        while len(records)<len(rows):
            reply=retry_rpc(address,{"action":"poll","key":key,"offset":len(records)-start})
            if reply.get("missing"):
                address = ensure(args.device)
                start = submit_remaining(address, job, key, args.output, len(records))
                continue
            if "count" not in reply:
                start = submit_remaining(address, job, key, args.output, len(records))
                continue
            if reply.get("phase")=="failed": raise RuntimeError(reply["error"])
            if reply.get("model"): publish(args.output/"model.json",encoded(reply["model"]))
            new=reply.get("outputs",[])
            if new:
                i=len(records)
                if [r["id"] for r in new]!=[r["id"] for r in rows[i:i+len(new)]]: raise ValueError("Packet order mismatch")
                publish(receipts/f"{i:06d}.json",encoded(new))
                records.extend(new)
                print(f"{len(records)}/{len(rows)}",flush=True)
            elif reply.get("done"):
                raise RuntimeError("Incomplete completed job")
            else:
                time.sleep(12)
        retry_rpc(address,{"action":"forget","key":key})
    publish(args.output/"responses.jsonl",b"".join(encoded(r) for r in records))
    publish(args.output/"predictions.jsonl",b"".join(encoded({"id":r["id"],"predicted_label":classify(args.mode,r)}) for r in records))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,nargs="?")
    parser.add_argument("output",type=Path,nargs="?")
    parser.add_argument("--mode",choices=MODES)
    parser.add_argument("--prior",type=Path)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--max-tokens",type=int,default=512)
    parser.add_argument("--device",type=int,choices=range(6),default=2)
    parser.add_argument("--stop",action="store_true")
    args=parser.parse_args()
    if args.stop:
        print(retry_rpc(json.loads(SESSION.read_bytes())["address"],{"action":"stop"}))
    elif args.input and args.output and args.mode:
        run(args)
    else:
        parser.error("input, output, and --mode required")
