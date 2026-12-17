"""Diagnostic comparison of epistemic_v2-med, audit-med, ordinary-med, and epistemic_v2-xhigh."""

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(Path(__file__).resolve().parents[1]),
    str(ROOT / "scripts/generalization"),
]
import assess
import engine
import panels_ext


def load_panel(name):
    for base in (ROOT / "outputs/generalization/panels", ROOT / "outputs/research/panels"):
        inp = base / name / "input.jsonl"
        gld = base / name / "gold.jsonl"
        if inp.exists() and gld.exists():
            in_map = {r["id"]: r for r in map(json.loads, inp.read_text(encoding="utf-8").splitlines()) if r.get("id")}
            for r in map(json.loads, gld.read_text(encoding="utf-8").splitlines()):
                if r.get("id") in in_map:
                    in_map[r["id"]].update(r)
            return in_map
    raise FileNotFoundError(f"Panel not found: {name}")


def load_run(tag, panel):
    p = ROOT / f"outputs/research/runs/{panel}/{tag}/records.jsonl"
    if not p.exists():
        return None
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rid = r["id"].rsplit("_", 1)[0] if r["id"].endswith("_0") else r["id"]
        txt = r.get("text", "")
        ans = txt.split("</think>", 1)[1].strip() if "</think>" in txt else txt.strip()
        r["pred"] = engine.extract_label(r, use_forced=True)
        r["answer"] = ans
        out[rid] = r
    return out


LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")


def score_pairs(pairs):
    n = len(pairs)
    acc = sum(1 for a, b in pairs if a == b) / n if n else 0.0
    f1s = []
    recalls = {}
    for lab in LABELS:
        tp = sum(1 for a, b in pairs if a == lab and b == lab)
        fp = sum(1 for a, b in pairs if a != lab and b == lab)
        fn = sum(1 for a, b in pairs if a == lab and b != lab)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        recalls[lab] = r
        f1s.append(2 * p * r / (p + r) if (p + r) else 0.0)
    return {"accuracy": acc, "macro_f1": sum(f1s) / 3, "recalls": recalls}


def main():
    for panel in ("pilot", "public", "folio"):
        g = load_panel(panel)
        ord_m = load_run("ordinary-med-2048", panel)
        ep2_m = load_run("epistemic_v2-med-2048", panel)
        aud_m = load_run("audit-med-2048", panel)
        bal_m = load_run("balanced-med-2048", panel)
        biv_m = load_run("biverify-med-2048", panel)
        ep2_x = load_run("epistemic_v2-xhigh-3072", panel)
        print(f"\n================ {panel} (n={len(g)}) ================")
        for name, pm in [
            ("ord-med", ord_m), ("bal-med", bal_m), ("biv-med", biv_m),
            ("ep2-med", ep2_m), ("aud-med", aud_m), ("ep2-xh", ep2_x),
        ]:
            if pm is None:
                continue
            m = score_pairs([(g[i]["label"], pm[i]["pred"]) for i in g])
            rec = {k[:3]: round(v, 3) for k, v in m["recalls"].items()}
            extra = ""
            if panel == "public":
                by_s = {s: round(score_pairs([(g[i]["label"], pm[i]["pred"]) for i in g if g[i].get("source") == s])["macro_f1"], 4) for s in ("anli", "control", "wanli")}
                extra = f" | mean={sum(by_s.values())/3:.4f} {by_s}"
            elif panel == "pilot":
                by_r = {s: round(score_pairs([(g[i]["label"], pm[i]["pred"]) for i in g if g[i].get("source") == s])["accuracy"], 4) for s in ("r2a", "r2b")}
                extra = f" | r2a/r2b={by_r}"
            print(f"  {name:10s}: acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} rec={rec}{extra}")

        # 3-way votes
        combos = [
            ("ord+ep2+aud(tie=aud)", [ord_m, ep2_m, aud_m], aud_m),
            ("ord+ep2+aud(tie=ep2)", [ord_m, ep2_m, aud_m], ep2_m),
            ("bal+ep2+aud(tie=aud)", [bal_m, ep2_m, aud_m], aud_m),
            ("bal+ep2+aud(tie=ep2)", [bal_m, ep2_m, aud_m], ep2_m),
            ("5V(ord,bal,biv,ep2,aud)", [ord_m, bal_m, biv_m, ep2_m, aud_m], ep2_m),
        ]
        for cname, pms, tie in combos:
            if any(x is None for x in pms):
                continue
            mv = {}
            for i in g:
                c = Counter(pm[i]["pred"] for pm in pms).most_common()
                mv[i] = {"pred": c[0][0] if c[0][1] > len(pms) / 2 else tie[i]["pred"]}
            m = score_pairs([(g[i]["label"], mv[i]["pred"]) for i in g])
            extra = ""
            if panel == "public":
                by_s = {s: round(score_pairs([(g[i]["label"], mv[i]["pred"]) for i in g if g[i].get("source") == s])["macro_f1"], 4) for s in ("anli", "control", "wanli")}
                extra = f" | mean={sum(by_s.values())/3:.4f} {by_s}"
            elif panel == "pilot":
                by_r = {s: round(score_pairs([(g[i]["label"], mv[i]["pred"]) for i in g if g[i].get("source") == s])["accuracy"], 4) for s in ("r2a", "r2b")}
                extra = f" | r2a/r2b={by_r}"
            print(f"  {cname:25s}: acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f}{extra}")

        # Disagreement breakdown between ep2-med and aud-med
        dis = [i for i in g if ep2_m[i]["pred"] != aud_m[i]["pred"]]
        ep2_w = [i for i in dis if ep2_m[i]["pred"] == g[i]["label"]]
        aud_w = [i for i in dis if aud_m[i]["pred"] == g[i]["label"]]
        both_bad = [i for i in dis if ep2_m[i]["pred"] != g[i]["label"] and aud_m[i]["pred"] != g[i]["label"]]
        agree_bad = [i for i in g if ep2_m[i]["pred"] == aud_m[i]["pred"] and ep2_m[i]["pred"] != g[i]["label"]]
        oracle = len(g) - len(agree_bad) - len(both_bad)
        print(f"  dis(ep2 vs aud)={len(dis)}/{len(g)}: ep2_win={len(ep2_w)}, aud_win={len(aud_w)}, both_bad={len(both_bad)}, agree_bad={len(agree_bad)}, oracle={oracle}/{len(g)} ({oracle/len(g)*100:.2f}%)")

        # Show detailed cases on public ANLI where ep2 wins vs aud wins
        if panel == "public":
            print("\n  --- PUBLIC ANLI where ep2-med RIGHT & aud-med WRONG ---")
            for i in ep2_w:
                if g[i].get("source") != "anli":
                    continue
                print(f"    id={i} gold={g[i]['label']} ep2={ep2_m[i]['pred']} aud={aud_m[i]['pred']}")
                print(f"      C: {g[i]['claim'][:180]}")
                print(f"      E: {g[i]['evidence'][:260]}")
                print(f"      ep2_ans: {ep2_m[i].get('answer','')[:200]}")
            print("\n  --- PUBLIC ANLI where aud-med RIGHT & ep2-med WRONG ---")
            for i in aud_w:
                if g[i].get("source") != "anli":
                    continue
                print(f"    id={i} gold={g[i]['label']} ep2={ep2_m[i]['pred']} aud={aud_m[i]['pred']}")
                print(f"      C: {g[i]['claim'][:180]}")
                print(f"      E: {g[i]['evidence'][:260]}")

        if panel == "pilot":
            print("\n  --- PILOT where aud-med RIGHT & ep2-med WRONG ---")
            for i in aud_w:
                print(f"    id={i} src={g[i].get('source')} tag={g[i].get('tag')} gold={g[i]['label']} ep2={ep2_m[i]['pred']} aud={aud_m[i]['pred']}")
                print(f"      C: {g[i]['claim'][:180]}")
                print(f"      ep2_ans: {ep2_m[i].get('answer','')[:200]}")
            print("\n  --- PILOT where ep2-med RIGHT & aud-med WRONG ---")
            for i in ep2_w:
                print(f"    id={i} src={g[i].get('source')} tag={g[i].get('tag')} gold={g[i]['label']} ep2={ep2_m[i]['pred']} aud={aud_m[i]['pred']}")
                print(f"      C: {g[i]['claim'][:180]}")
                print(f"      ep2_ans: {ep2_m[i].get('answer','')[:200]}")
            print("\n  --- PILOT where BOTH ep2-med & aud-med WRONG (same pred) ---")
            for i in agree_bad:
                print(f"    id={i} src={g[i].get('source')} tag={g[i].get('tag')} gold={g[i]['label']} pred={ep2_m[i]['pred']}")
                print(f"      C: {g[i]['claim'][:180]}")
                print(f"      E: {g[i]['evidence'][:260]}")
                print(f"      ep2_ans: {ep2_m[i].get('answer','')[:200]}")


        if panel == "pilot" and ep2_x is not None:
            print("\n  --- PILOT where ep2-xh RIGHT & ep2-med WRONG ---")
            for i in sorted(g):
                if ep2_x[i]["pred"] == g[i]["label"] and ep2_m[i]["pred"] != g[i]["label"]:
                    print(f"    id={i} src={g[i].get('source')} gold={g[i]['label']} ep2m={ep2_m[i]['pred']} audm={aud_m[i]['pred']} ep2x={ep2_x[i]['pred']} (tok_m={ep2_m[i].get('completion_tokens')} tok_x={ep2_x[i].get('completion_tokens')})")
                    print(f"      C: {g[i]['claim'][:180]}")
                    print(f"      ep2x_ans: {ep2_x[i]['answer'].replace(chr(10),' ')[:220]}")
            print("\n  --- PILOT where ep2-med RIGHT & ep2-xh WRONG ---")
            for i in sorted(g):
                if ep2_m[i]["pred"] == g[i]["label"] and ep2_x[i]["pred"] != g[i]["label"]:
                    print(f"    id={i} src={g[i].get('source')} gold={g[i]['label']} ep2m={ep2_m[i]['pred']} audm={aud_m[i]['pred']} ep2x={ep2_x[i]['pred']}")
                    print(f"      C: {g[i]['claim'][:180]}")
            print("\n  --- PILOT where BOTH ep2-xh & ep2-med WRONG ---")
            for i in sorted(g):
                if ep2_x[i]["pred"] != g[i]["label"] and ep2_m[i]["pred"] != g[i]["label"]:
                    print(f"    id={i} src={g[i].get('source')} gold={g[i]['label']} ep2m={ep2_m[i]['pred']} audm={aud_m[i]['pred']} ep2x={ep2_x[i]['pred']}")
                    print(f"      C: {g[i]['claim'][:180]}")
                    print(f"      E: {g[i]['evidence'][:340]}")


if __name__ == "__main__":
    main()
