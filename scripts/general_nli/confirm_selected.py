"""Evaluate the already registered procedure and freeze it for one final test."""

import json

from apply_method import PUBLIC_INPUTS, run_method
from final_eval import ROOT, RUN, RESULT, encoded, freeze, publish, verify_selection
from invariance import assess
from score_external import score


def relative(path):
    return path.relative_to(ROOT).as_posix()


def main():
    spec = json.loads((RESULT / "selection.json").read_bytes())["candidate"]
    verify_selection(spec)
    public = RUN.parent
    outputs = public / "registered"
    for panel in ("qualification", "renaming"):
        print("Registered external panel", panel, flush=True)
        run_method(public / PUBLIC_INPUTS[panel], spec["inference"], outputs / panel)
    qual_answers = outputs / "qualification/predictions.jsonl"
    confirmation = score(public / "public_panel/qual_gold.jsonl", qual_answers)
    qual_report = RESULT / "qualification.json"
    publish(qual_report, encoded(confirmation))
    rename_answers = outputs / "renaming/predictions.jsonl"
    rename_report = RESULT / "selected_renaming.json"
    publish(rename_report, encoded(assess(rename_answers)))
    confirmed = {**spec, "files":sorted(set(spec["files"]) | {
        relative(qual_answers), relative(qual_report), relative(rename_answers), relative(rename_report)}),
        "external_confirmation":{"predictions":relative(qual_answers), "report":relative(qual_report)}}
    publish(RESULT / "confirmed_candidate.json", encoded(confirmed))
    freeze(confirmed)
    metrics = confirmation["metrics"]
    print("Frozen. External qualification", metrics["correct"], "/", metrics["n"],
          "macro F1", metrics["macro_f1"], flush=True)


if __name__ == "__main__":
    main()
