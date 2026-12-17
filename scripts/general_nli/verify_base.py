"""Hash the existing server weights in individual read-only SSH operations."""

import hashlib
import json
import shlex
import sys
import time
from pathlib import Path
from paramiko import AuthenticationException, BadHostKeyException, SSHException

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"src"))
from final_eval import encoded,publish,RESULT,RUN
from ssh_transport import connect


MODEL="/root/ab_finetune27b_20261030/models/Qwen3.8-27B"


def command(cmd):
    attempt = 0
    while True:
        try:
            with connect() as s:
                _,out,err=s.exec_command(cmd,timeout=90)
                data=out.read()
                if out.channel.recv_exit_status()!=0 or not data:
                    raise OSError("Remote read did not complete: "+err.read().decode(errors="replace")[-300:])
                return data
        except (AuthenticationException, BadHostKeyException):
            raise
        except (OSError, EOFError, SSHException) as exc:
            if attempt in (0, 3) or attempt % 10 == 0:
                print(f"Weight verification waiting for SSH ({type(exc).__name__})", flush=True)
            time.sleep(min(4 * (2 ** min(attempt, 4)), 60))
            attempt += 1


def main():
    blob=command("cat "+MODEL+"/verified_download.json")
    manifest=json.loads(blob)
    marker=hashlib.sha256(blob).hexdigest()
    checked=[]
    for entry in manifest["files"]:
        name=entry["Path"]
        if not (name.endswith(".safetensors") or name in ("config.json","model.safetensors.index.json","tokenizer.json","tokenizer_config.json","chat_template.jinja")):
            continue
        receipt=RUN.parent/"backend"/"weight_hashes"/marker/(Path(name).name+".json")
        if receipt.exists():
            v=json.loads(receipt.read_bytes())
        else:
            actual=command("nice -n 15 ionice -c 3 sha256sum -- "+shlex.quote(MODEL+"/"+name)).split()[0].decode()
            v={"file":name,"sha256":actual,"size":entry["Size"]}
            if actual!=entry["Sha256"]:
                raise ValueError("Weight/config hash mismatch: "+name)
            publish(receipt,encoded(v))
        if v["sha256"]!=entry["Sha256"]:
            raise ValueError("Cached hash mismatch: "+name)
        checked.append(v)
    weights=[x for x in checked if x["file"].endswith(".safetensors")]
    if len(weights)!=18:
        raise ValueError("Unexpected weight shard count")
    report={"model_id":manifest["model_id"],"record_sha256":marker,"checked":checked,
            "weight_bytes":sum(x["size"] for x in weights)}
    publish(RESULT/"base_model_verification.json",encoded(report))
    print(report["model_id"],len(weights),report["weight_bytes"],marker)


if __name__=="__main__":
    main()
