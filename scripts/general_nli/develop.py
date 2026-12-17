"""Run the general 27B comparison on the fixed external development panel."""

import argparse
from types import SimpleNamespace

from resident_judge import ROOT, ensure, plan_job, run, saved_records, submit_remaining
from final_eval import RESULT, publish, encoded
from score_external import score


def main(submit_only):
    panel=ROOT/"outputs/general_nli/public_panel"
    out=ROOT/"outputs/general_nli/27b"
    cases=[
        ("choice","choice-full",1,False),
        ("think","think-screen",1536,True),
        ("ordinary","ordinary-full",1,False),
        ("historical","historical-full",384,False),
        ("think","think-full-3072",3072,False),
        ("deliberate","deliberate-full",384,False),
        ("ordinary-think","ordinary-think-full",3072,False),
    ]
    address = None
    for mode,name,budget,quick in cases:
        folder=out/name
        print("External development:",name,flush=True)
        inp=panel/("dev_quick_input.jsonl" if quick else "dev_input.jsonl")
        args = SimpleNamespace(input=inp,output=folder,prior=None,mode=mode,batch=24,
                               max_tokens=budget,device=2)
        if submit_only:
            rows, job, key = plan_job(args)
            saved = saved_records(rows, folder)
            if len(saved) < len(rows):
                address = address or ensure(args.device)
                submit_remaining(address, job, key, folder, len(saved))
                print("Submitted",name,flush=True)
            continue
        run(args)
        result=score(panel/"dev_gold.jsonl",folder/"predictions.jsonl",subset=quick)
        publish(RESULT/(name+".json"),encoded(result))
        m=result["metrics"]
        print(m["correct"],"/",m["n"],"macro F1",m["macro_f1"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit-only", action="store_true")
    main(parser.parse_args().submit_only)
