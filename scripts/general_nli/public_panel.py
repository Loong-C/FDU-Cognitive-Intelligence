"""Build label-balanced external panels using only pinned public NLI distributions."""

import io
import json
import random
import urllib.request
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/general_nli/public_panel"
ANLI = "https://huggingface.co/datasets/facebook/anli/resolve/8e4813d81f46d313dac7892e1c28076917cfcdf9/plain_text/"
WANLI = "https://huggingface.co/datasets/alisawuffles/WANLI/resolve/61c95318fd71c55b6ba355d76253254615f387ec/"
LABELS = ["SUPPORTS", "NOT ENOUGH INFO", "REFUTES"]


def rank(text):
    return sha256(text.encode()).hexdigest()


def fetch(url, path):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=90) as stream:
            data = stream.read()
        path.write_bytes(data)
    return path.read_bytes()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pools = defaultdict(list)
    sources = {}
    for part, official in [("dev", "dev_r3"), ("qual", "test_r3")]:
        filename = official + "-00000-of-00001.parquet"
        data = fetch(ANLI + filename, OUT / filename)
        sources[ANLI + filename] = sha256(data).hexdigest()
        for r in pq.read_table(io.BytesIO(data)).to_pylist():
            pools[part].append(("anli", r["uid"], r["premise"], r["hypothesis"], LABELS[r["label"]]))
    raw = fetch(WANLI + "test.jsonl", OUT / "wanli_test.jsonl")
    sources[WANLI + "test.jsonl"] = sha256(raw).hexdigest()
    for r in map(json.loads, raw.splitlines()):
        # Source-sentence hashes allocate complete groups before selecting examples.
        part = "dev" if int(rank(r["premise"].strip().casefold())[:8],16) % 2 == 0 else "qual"
        label = {"entailment":LABELS[0], "neutral":LABELS[1], "contradiction":LABELS[2]}[r["gold"]]
        pools[part].append(("wanli", str(r["id"]), r["premise"], r["hypothesis"], label))
    seen = set()
    output_hashes = {}
    for part in ["dev", "qual"]:
        cells = defaultdict(list)
        for s,uid,e,c,y in sorted(pools[part], key=lambda r:rank("general-panel-v1/"+part+"/"+r[0]+"/"+r[1])):
            group = " ".join(e.casefold().split())
            if group in seen or len(cells[s,y]) >= 24:
                continue
            seen.add(group)
            cells[s,y].append((s,uid,e,c,y))
        if len(cells)!=6 or any(len(v)!=24 for v in cells.values()):
            raise ValueError("Incomplete source/label strata")
        # Interleaving keeps every prefix of length 6*k balanced.
        keys = sorted(cells)
        rows = [cells[k][i] for i in range(24) for k in random.Random(1959+i).sample(keys, len(keys))]
        inputs = [{"id":rank("panel/"+s+"/"+uid)[:24], "claim":c, "evidence":e} for s,uid,e,c,y in rows]
        gold = [{"id":r["id"], "label":x[4],"source":x[0],"original_id":x[1]} for r,x in zip(inputs,rows)]
        for name, records in [(part+"_input",inputs),(part+"_gold",gold)] + ([(part+"_quick_input",inputs[:36])] if part=="dev" else []):
            blob=b"".join((json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n").encode() for r in records)
            dest=OUT/(name+".jsonl")
            if dest.exists() and dest.read_bytes()!=blob:
                raise ValueError(f"Previously fixed file has changed: {dest.name}")
            dest.write_bytes(blob)
            output_hashes[dest.name]=sha256(blob).hexdigest()
    (OUT/"manifest.json").write_text(json.dumps({"sources":sources,"output_sha256":output_hashes,
        "rows_per_panel":144,"per_source_per_label":24,"quick_dev":36},indent=2)+"\n",encoding="utf-8")
    print("Fixed 144 development and 144 qualification rows, 36-row development screen.")


if __name__=="__main__":
    main()
