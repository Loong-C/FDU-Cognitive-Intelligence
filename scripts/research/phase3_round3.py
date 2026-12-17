"""Phase 3 Round 3:
1. Validate epistemic_v2-med-2048 on high-power anli_r3_dev (301).
2. Test Polarity-Dual Verification (PDV) on epistemic_v2-med-2048 (pilot + public).
3. Validate epistemic_v2-xhigh-3072 on anli_r3_dev (301) + folio (204).
4. Test Polarity-Dual Verification (PDV) on epistemic_v2-xhigh-3072 (pilot + public).
5. Validate ordinary-med-2048 on anli_r3_dev (301) for full committee/ensemble evaluation.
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
import polarity_dual as pdv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[0, 2, 3, 4, 5])
    a = p.parse_args()
    t0 = time.monotonic()

    spec_med = dict(budget=2048, thinking=True, reasoning_effort="medium", force_close_think=True, probe_logprobs=True, batch=24, block_size=41)
    spec_xh = dict(budget=3072, thinking=True, reasoning_effort="xhigh", force_close_think=True, probe_logprobs=True, batch=24, block_size=41)

    print("\n================ P3-R3 STEP 1: epistemic_v2-med-2048 on anli_r3_dev (301) ================", flush=True)
    p2.run_config_on_panel("epistemic_v2-med-2048", "anli_r3_dev", "epistemic_v2", spec_med, a.devices)

    print("\n================ P3-R3 STEP 2: PDV on epistemic_v2-med-2048 (pilot + public) ================", flush=True)
    for pn in ("pilot", "public"):
        pdv.run_pdv(pn, "epistemic_v2", "medium", 2048, a.devices, base_tag="epistemic_v2-med-2048")

    print("\n================ P3-R3 STEP 3: epistemic_v2-xhigh-3072 on anli_r3_dev (301) + folio (204) ================", flush=True)
    for pn in ("anli_r3_dev", "folio"):
        p2.run_config_on_panel("epistemic_v2-xhigh-3072", pn, "epistemic_v2", spec_xh, a.devices)

    print("\n================ P3-R3 STEP 4: PDV on epistemic_v2-xhigh-3072 (pilot + public) ================", flush=True)
    for pn in ("pilot", "public"):
        pdv.run_pdv(pn, "epistemic_v2", "xhigh", 3072, a.devices, base_tag="epistemic_v2-xhigh-3072")

    print("\n================ P3-R3 STEP 5: ordinary-med-2048 on anli_r3_dev (301) ================", flush=True)
    p2.run_config_on_panel("ordinary-med-2048", "anli_r3_dev", "ordinary", spec_med, a.devices)

    print(f"\nFinished Phase 3 Round 3 in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
