"""Cleanly stop resident research workers on the remote Ascend server."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as eng


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="*", default=None)
    a = p.parse_args()
    eng.stop_workers(a.devices if a.devices else None)
