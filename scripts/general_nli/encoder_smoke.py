"""Write an original synthetic fixture, including paired early and late evidence."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output_dir", type=Path)
    args = p.parse_args()
    quiet = "The room has a wooden table. " * 100
    rows = [
        ("single-e", "Rita bought an orange umbrella.", "Rita bought an umbrella.", "SUPPORTS"),
        ("single-c", "The case is empty.", "There is a book inside the case.", "REFUTES"),
        ("single-n", "A garden borders the school.", "The garden has red roses.", "NOT ENOUGH INFO"),
        ("early-e", "The drawer contains a key. " + quiet, "There is a key in the drawer.", "SUPPORTS"),
        ("late-e", quiet + "The drawer contains a key.", "There is a key in the drawer.", "SUPPORTS"),
        ("late-c", quiet + "The drawer is empty.", "There is a key in the drawer.", "REFUTES"),
        ("long-n", quiet, "There is a key in the drawer.", "NOT ENOUGH INFO"),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ["input", "gold"]:
        with (args.output_dir / f"smoke_{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for key, evidence, claim, label in rows:
                data = {"evidence": evidence, "claim": claim} if name == "input" else {"label": label}
                f.write(json.dumps({"id": key, **data}) + "\n")


if __name__ == "__main__":
    main()
