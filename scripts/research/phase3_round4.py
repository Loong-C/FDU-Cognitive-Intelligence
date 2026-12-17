"""Phase 3 Round 4:
Test principled epistemic_v3 (fixing Bugs A-F + full-premise scan) and audit_v2
at reasoning_effort='medium' (budget=3072, budget-forcing + logprobs), plus
complete the Phase 2 ablation for audit-med-2048 on anli_r3_dev (301).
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
    spec_med2k = dict(
        budget=2048,
        thinking=True,
        reasoning_effort="medium",
        force_close_think=True,
        probe_logprobs=True,
        batch=24,
        block_size=41,
    )

    print("\n================ P3-R4 STEP 1: epistemic_v3-med-3072 on pilot, public, anli_r3_dev, folio ================", flush=True)
    for pn in ("pilot", "public", "anli_r3_dev", "folio"):
        p2.run_config_on_panel("epistemic_v3-med-3072", pn, "epistemic_v3", spec_med3k, a.devices)

    print("\n================ P3-R4 STEP 2: audit-med-2048 on anli_r3_dev (301) [ablation] ================", flush=True)
    p2.run_config_on_panel("audit-med-2048", "anli_r3_dev", "audit", spec_med2k, a.devices)

    print("\n================ P3-R4 STEP 3: audit_v2-med-3072 on pilot, public, anli_r3_dev, folio ================", flush=True)
    for pn in ("pilot", "public", "anli_r3_dev", "folio"):
        p2.run_config_on_panel("audit_v2-med-3072", pn, "audit_v2", spec_med3k, a.devices)

    print(f"\nFinished Phase 3 Round 4 in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
