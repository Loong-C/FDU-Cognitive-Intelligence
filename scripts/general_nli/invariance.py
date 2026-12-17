"""Independent synthetic check: logically identical items with unfamiliar names."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from final_eval import encoded, publish, sha, RUN


WORLDS = [
    ("In the only race, {a} crossed the line before {b}. There were no ties.",
     ["{b} finished after {a}.", "{b} finished before {a}.", "{a} wore gloves during the race."]),
    ("{a} sent exactly one parcel to {b} on Monday. It contained only chalk.",
     ["{b} was the recipient of a parcel from {a} on Monday.", "The parcel that {a} sent to {b} contained a pen.", "{b} opened the parcel on Monday."]),
    ("At noon exactly one of the two lamps was on. The lamp marked {a} was on. The other lamp was marked {b}.",
     ["The lamp marked {b} was off at noon.", "The lamp marked {a} was off at noon.", "The lamp marked {b} was on at dawn."]),
    ("Every object in case {a} is made of clay. The seal marked {b} is in case {a}.",
     ["The seal marked {b} is made of clay.", "Nothing in case {a} is made of clay.", "Case {a} is made of clay."]),
    ("On Tuesday {a} lent a scarf to {b}. On Wednesday {b} returned that scarf to {a}.",
     ["{a} received the scarf back on Wednesday.", "The scarf was never returned to {a}.", "{a} bought the scarf on Monday."]),
    ("There are exactly two rooms, {a} and {b}. Only room {a} has a window.",
     ["Room {b} has no window.", "Both {a} and {b} have windows.", "Room {a} has two doors."]),
    ("The labels {a} and {b} name different boxes. Each contains exactly three coins.",
     ["Box {b} contains three coins.", "Box {a} contains more than three coins.", "A coin in box {a} is silver."]),
    ("{a} and {b} each signed the red sheet. Neither signed the blue sheet.",
     ["{b} signed the red sheet.", "{a} signed the blue sheet.", "{a} signed before {b}."]),
]
NAMES = [("Mira","Davin"),("Ostrel","Calven"),("Veylo","Nimrek")]
OUT = RUN.parent/"invariance"
LABELS = ("SUPPORTS","REFUTES","NOT ENOUGH INFO")


def build():
    inputs,gold=[],[]
    for w,(premise,claims) in enumerate(WORLDS):
        for j,(claim,label) in enumerate(zip(claims,LABELS)):
            for variant,(a,b) in enumerate(NAMES):
                key=sha(f"independent-renaming/{w}/{j}/{variant}".encode())[:24]
                inputs.append({"id":key,"evidence":premise.format(a=a,b=b),"claim":claim.format(a=a,b=b)})
                gold.append({"id":key,"label":label,"family":f"{w}/{j}","renaming":variant})
    publish(OUT/"input.jsonl",b"".join(encoded(r) for r in sorted(inputs,key=lambda x:x["id"])))
    publish(OUT/"gold.jsonl",b"".join(encoded(r) for r in gold))


def assess(path):
    preds={r["id"]:r["predicted_label"] for r in map(json.loads,path.read_bytes().splitlines())}
    gold=list(map(json.loads,(OUT/"gold.jsonl").read_bytes().splitlines()))
    if set(preds)!={r["id"] for r in gold}:
        raise ValueError("Incomplete renaming predictions")
    families={}
    for r in gold:
        families.setdefault(r["family"],[]).append(preds[r["id"]])
    pairs=[(x,y) for answers in families.values() for x,y in combinations(answers,2)]
    result={"n":len(gold),"correct":sum(preds[r["id"]]==r["label"] for r in gold),
            "families":len(families),"fully_consistent":sum(len(set(x))==1 for x in families.values()),
            "consistent_name_pairs":sum(x==y for x,y in pairs),"name_pairs":len(pairs)}
    print(json.dumps(result))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",type=Path)
    parser.add_argument("--report",type=Path)
    a=parser.parse_args()
    build()
    if a.predictions:
        result=assess(a.predictions)
        if a.report: publish(a.report,encoded(result))
