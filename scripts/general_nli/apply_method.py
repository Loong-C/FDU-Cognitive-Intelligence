"""Apply one fixed, externally selected NLI procedure to a public panel or the frozen final."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from budgeted_judge import CONTEXT_LIMIT, TOKENIZER_DIR, run as budgeted_run
from cascade import adjudicate
from fallback import combine
from final_eval import RUN, encoded, prepare, publish, score, seal, verified_freeze, verify_selection
from vote import majority
from transport_batches import run_in_blocks


PUBLIC_INPUTS = {
    "short":"public_panel/dev_input.jsonl", "long":"long_public/input.jsonl",
    "qualification":"public_panel/qual_input.jsonl", "renaming":"invariance/input.jsonl",
}


def run_method(inputs, inference, output):
    strategy = inference["strategy"]
    if strategy not in {"single", "invalid_fallback", "disagreement_review", "majority"}:
        raise ValueError("Unknown inference strategy")
    batch = inference.get("batch", 24)
    if not isinstance(batch, int) or not 1 <= batch <= 128:
        raise ValueError("The host submission batch must be between 1 and 128")
    publish(output / "procedure.json", encoded(inference))

    def runner(args):
        args.tokenizer_dir = TOKENIZER_DIR
        args.context_limit = CONTEXT_LIMIT
        args.overlap_chars = 160
        args.batch = batch
        budgeted_run(args, runner=run_in_blocks)

    def stage(spec, name):
        directory = output / name
        runner(SimpleNamespace(input=inputs, output=directory, prior=None, mode=spec["mode"],
                               max_tokens=spec["max_tokens"], device=2, batch=batch))
        return directory

    primary = stage(inference["primary"], "primary")
    if strategy == "single":
        publish(output / "predictions.jsonl", (primary / "predictions.jsonl").read_bytes())
        return
    secondary = stage(inference["secondary"], "secondary")
    if strategy == "majority":
        tertiary = stage(inference["tertiary"], "tertiary")
        majority([path / "predictions.jsonl" for path in (primary, secondary, tertiary)], output)
    elif strategy == "invalid_fallback":
        combine(primary / "predictions.jsonl", secondary / "predictions.jsonl", output)
    else:
        adjudicate(inputs, secondary, primary, output, inference["review_max_tokens"], runner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    public = tasks.add_parser("public")
    public.add_argument("spec", type=Path, help="Candidate JSON with an inference object")
    public.add_argument("panel", choices=PUBLIC_INPUTS)
    public.add_argument("output", type=Path)
    tasks.add_parser("final")
    args = parser.parse_args()
    if args.task == "final":
        spec = verified_freeze()["candidate"]
        prepare()
        run_method(RUN / "input.jsonl", spec["inference"], RUN / "method")
        seal(RUN / "method/predictions.jsonl")
        score()
    else:
        spec = json.loads(args.spec.read_bytes())
        if args.panel == "qualification":
            verify_selection(spec)
        run_method(RUN.parent / PUBLIC_INPUTS[args.panel], spec["inference"], args.output)


if __name__ == "__main__":
    main()
