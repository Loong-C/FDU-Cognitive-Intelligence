"""Ask the same base model for a fresh reading where two general NLI methods disagree."""

import argparse
import json
from pathlib import Path

from resident_judge import ROOT, encoded, publish, run
from types import SimpleNamespace


def read(path):
    rows=list(map(json.loads,path.read_bytes().splitlines()))
    result={r["id"]:r for r in rows}
    if len(result)!=len(rows): raise ValueError(f"Duplicate IDs in {path}")
    return result


def adjudicate(inputs,fast,reasoning,output,budget,runner=run):
    items=read(inputs)
    a=read(fast/"predictions.jsonl")
    b=read(reasoning/"predictions.jsonl")
    arguments=read(reasoning/"responses.jsonl")
    if not items.keys()==a.keys()==b.keys()==arguments.keys():
        raise ValueError("Cascade stages must cover identical IDs")
    subset=[]
    drafts=[]
    for key,row in items.items():
        first,second=a[key]["predicted_label"],b[key]["predicted_label"]
        if first==second and first!="INVALID":
            continue
        text=arguments[key]["text"].rsplit("</think>",1)[-1].strip()
        if len(text)>1800: text=text[-1800:]
        drafts.append({"id":key,"text":f"One reading: {first}. Another reading: {second}.\nSecond reader's response: {text}"})
        subset.append(row)
    if subset:
        review_input=output/"disagreements.jsonl"
        review_prior=output/"prior.jsonl"
        publish(review_input,b"".join(encoded(r) for r in subset))
        publish(review_prior,b"".join(encoded(r) for r in drafts))
        runner(SimpleNamespace(input=review_input,output=output/"review",prior=review_prior,mode="review",
                               device=2,batch=24,max_tokens=budget))
        review=read(output/"review/predictions.jsonl")
    else:
        review={}
    preds=[review.get(key,b[key]) for key in items]
    publish(output/"predictions.jsonl",b"".join(encoded(r) for r in preds))
    publish(output/"routes.json",encoded({"items":len(items),"agreement":len(items)-len(subset),"adjudicated":len(subset)}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["input","fast","reasoning","output"]:
        p.add_argument(name,type=Path)
    p.add_argument("--max-tokens",type=int,default=3072)
    args=p.parse_args()
    adjudicate(args.input,args.fast,args.reasoning,args.output,args.max_tokens)
