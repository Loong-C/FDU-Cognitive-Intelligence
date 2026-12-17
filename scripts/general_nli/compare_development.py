"""Compare complete candidate procedures on the same three independent sources."""

import argparse
import json

from final_eval import RESULT, RUN, encoded, publish
from fallback import combine
from source_scores import measure
from vote import majority


RUNS = RUN.parent / "27b"
STAGES = {
    "historical": (384, "historical-full", "historical-long"),
    "ordinary": (1, "ordinary-full", "ordinary-long"),
    "deliberate": (384, "deliberate-full", "deliberate-long"),
    "think": (3072, "think-full-3072", "think3072-long"),
    "ordinary-think": (3072, "ordinary-think-full", "ordinary-think-long"),
    "fewshot": (1, "fewshot-full", "fewshot-long"),
    "ordinary-rotate-1": (1, "ordinary-rotate-1", "ordinary-rotate-1-long"),
    "ordinary-rotate-2": (1, "ordinary-rotate-2", "ordinary-rotate-2-long"),
}
PROCEDURES = [(m, "single", (m,)) for m in ("historical", "ordinary", "deliberate",
                                               "think", "ordinary-think", "fewshot")]
PROCEDURES += [(m + "-fallback", "invalid_fallback", (m, "ordinary"))
               for m in ("historical", "deliberate", "think", "ordinary-think")]
PROCEDURES += [
    ("three-readers", "majority", ("think", "deliberate", "historical")),
    ("label-rotation", "majority", ("ordinary", "ordinary-rotate-1", "ordinary-rotate-2")),
    ("disagreement-review", "disagreement_review", ("think", "ordinary")),
]


def assess(name, strategy, stages):
    outputs, receipts = [], []
    for index, panel in ((1, "short"), (2, "long")):
        folders = [RUNS / STAGES[stage][index] for stage in stages]
        files = [folder / "predictions.jsonl" for folder in folders]
        if not all(path.is_file() for path in files):
            return
        if strategy == "disagreement_review":
            source = RUNS / ("ordinary-think3072-review" + ("-long" if panel == "long" else ""))
            if not (source / "predictions.jsonl").exists():
                return
            if (source / "review/responses.jsonl").exists():
                receipts.append(source / "review/responses.jsonl")
        elif strategy == "single":
            source = folders[0]
        else:
            source = RUN.parent / "comparison" / name / panel
            if strategy == "majority":
                majority(files, source)
            else:
                combine(*files, source)
        outputs.append(source / "predictions.jsonl")
        receipts.extend(folder / "responses.jsonl" for folder in folders)
    inference = {"strategy":strategy, "batch":120}
    for key, mode in zip(("primary", "secondary", "tertiary"), stages):
        inference[key] = {"mode":mode, "max_tokens":STAGES[mode][0]}
    if strategy == "disagreement_review":
        inference["review_max_tokens"] = 3072
    report = measure(*outputs)
    counts = {"requests":0, "completion_tokens":0, "prompt_tokens":0}
    for path in receipts:
        for record in map(json.loads, path.read_bytes().splitlines()):
            counts["requests"] += 1
            for key in ("completion_tokens", "prompt_tokens"):
                counts[key] += record[key]
    return {**report, "inference":inference, "development_cost":counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    complete = {}
    pending = []
    for name, strategy, stages in PROCEDURES:
        report = assess(name, strategy, stages)
        if report is None:
            pending.append(name)
        else:
            complete[name] = report
    for name in sorted(complete, key=lambda x: -complete[x]["mean_source_macro_f1"]):
        r = complete[name]
        print(name, round(r["mean_source_macro_f1"], 4), round(r["mean_source_accuracy"], 4),
              r["development_cost"]["completion_tokens"], flush=True)
    if pending:
        print("Pending", ", ".join(pending), flush=True)
        if args.save:
            raise RuntimeError("Development comparison is incomplete")
    elif args.save:
        best = max(r["mean_source_macro_f1"] for r in complete.values())
        close = [k for k,r in complete.items() if r["mean_source_macro_f1"] >= best - .005]
        def cost(name):
            c = complete[name]["development_cost"]
            return c["completion_tokens"], c["prompt_tokens"], c["requests"], name
        winner = min(close, key=cost)
        publish(RESULT / "development_comparison.json", encoded({
            "candidates":complete, "within_tolerance":sorted(close), "selected_bf16_candidate":winner,
            "tolerance":.005, "sources":["anli", "wanli", "control"]}))
        print("BF16 selection", winner)


if __name__ == "__main__":
    main()
