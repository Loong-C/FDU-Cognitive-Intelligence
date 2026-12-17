"""Build a strictly disjoint ProofWriter OWA development panel (pw_owa_dev) for diagnosing
deductive rule-chaining errors, with ZERO evidence/world overlap with external1/external2/external3.
"""

from collections import Counter, defaultdict
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(ROOT / "src"),
    str(ROOT / "scripts/general_nli"),
    str(ROOT / "scripts/generalization"),
]

import pyarrow.parquet as pq
import panels_ext as pe
from study import OUT as GEN_OUT, digest, encoded, lines, publish, sha

PW_DEV_URL = "https://huggingface.co/datasets/rlhf-and-friends/proofwriter/resolve/9be2d7bac9fe776c2b9155259a907838e90cf559/OWA/dev.parquet"
S, R, U = "SUPPORTS", "REFUTES", "NOT ENOUGH INFO"


def main():
    blocked = pe.blocked_evidence_hashes()
    # Explicitly also add all external1/2/3 evidence hashes AND theory hashes
    for b in ("external1", "external2", "external3"):
        for r in lines(GEN_OUT / "panels" / b / "input.jsonl"):
            blocked.add(digest(r["evidence"]))

    dev_path = pe.RES_OUT / "sources/proofwriter_owa_dev.parquet"
    source_tag = "OWA/dev.parquet"
    if not dev_path.exists():
        try:
            with urlopen(PW_DEV_URL, timeout=60) as stream:
                data = stream.read()
            publish(dev_path, data)
            print(f"Downloaded {source_tag} ({len(data)} bytes, sha256={sha(data)})")
        except Exception as ex:
            print(f"Could not download OWA/dev.parquet ({ex}); falling back to unused disjoint worlds in local proofwriter.parquet")
            dev_path = GEN_OUT / "sources/proofwriter.parquet"
            source_tag = "OWA/test.parquet(strictly_disjoint_worlds)"

    tbl = pq.read_table(dev_path)
    theories = defaultdict(list)
    seen = {}
    for theory in tbl.to_pylist():
        txt = theory["theory_text"]
        g = digest(txt)
        if g in blocked:
            continue
        for q in theory["questions"]:
            row = pe.make_pair("proofwriter", q["text"], txt, {"True": S, "False": R, "Unknown": U}[q["answer"]], group=g)
            uid = row[0]["id"]
            if uid not in seen:
                seen[uid] = row[1]["label"]
                theories[g].append(row)

    # Pick deterministic worlds until ~336 questions (matching external batch size)
    picked = []
    n_worlds = 0
    for g in sorted(theories, key=lambda x: digest("pw_dev_2026/" + x)):
        if len(picked) >= 336:
            break
        picked.extend(theories[g])
        n_worlds += 1

    # Hard assert ZERO overlap with blocked hashes
    picked_hashes = {digest(a["evidence"]) for a, _ in picked}
    overlap = picked_hashes & blocked
    if overlap:
        raise ValueError(f"Leakage detected: {len(overlap)} overlapping worlds!")

    manifest = pe.write_panel("pw_owa_dev", picked)
    manifest["worlds"] = n_worlds
    manifest["source_file"] = source_tag
    manifest["zero_overlap_verified"] = True
    publish(pe.RES_REP / "pw_owa_dev_manifest.json", encoded(manifest))
    print("Built pw_owa_dev:", manifest)


if __name__ == "__main__":
    main()
