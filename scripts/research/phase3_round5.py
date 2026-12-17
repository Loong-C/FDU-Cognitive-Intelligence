"""Phase 3 Round 5:
Test surgically upgraded audit_v3-med-3072 and epistemic_v4-med-3072 across
pilot (183), public (192), anli_r3_dev (301), and folio (204).
"""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(ROOT / "src"),
    str(ROOT / "scripts/general_nli"),
    str(ROOT / "scripts/generalization"),
]

import phase2_ablations as p2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[0, 2, 3, 4, 5])
    a = p.parse_args()
    t0 = time.monotonic()

    spec_med3k = dict(
        budget=3072,
        thinking=True,
        reasoning_effort="medium",
        force_close_think=True,
        probe_logprobs=True,
        batch=24,
        block_size=41,
    )

    print("\n================ P3-R5 STEP 1: audit_v3-med-3072 on pilot, public, anli_r3_dev, folio ================", flush=True)
    for pn in ("pilot", "public", "anli_r3_dev", "folio"):
        p2.run_config_on_panel("audit_v3-med-3072", pn, "audit_v3", spec_med3k, a.devices)

    print("\n================ P3-R5 STEP 2: epistemic_v4-med-3072 on pilot, public, anli_r3_dev, folio ================", flush=True)
    for pn in ("pilot", "public", "anli_r3_dev", "folio"):
        p2.run_config_on_panel("epistemic_v4-med-3072", pn, "epistemic_v4", spec_med3k, a.devices)

    print(f"\nFinished Phase 3 Round 5 in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
