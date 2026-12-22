"""Run the full pipeline: graph checks -> structural matrices -> masks ->
regions -> region matrices -> elimination."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

STEPS = [
    "check_values.py",
    "check_ir.py",
    "check_toposort.py",
    "numbering.py",
    "b_in.py",
    "b_out.py",
    "a_op.py",
    "kappa.py",
    "check_folding.py",
    "alpha_v.py",
    "rules.py",
    "alpha_fixed_point.py",
    "alpha_propagation.py",
    "regions.py",
    "region_matrices.py",
    "elimination.py",
]


def run_step(step: str) -> int:
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    for attempt in range(3):
        try:
            return subprocess.call([sys.executable, str(SRC / step)], cwd=ROOT, env=env)
        except PermissionError:
            # Windows occasionally refuses process creation; retry
            if attempt == 2:
                raise
            time.sleep(1)
    return -1


def main() -> int:
    for step in STEPS:
        print(f"\n{'=' * 70}\n>>> {step}\n{'=' * 70}", flush=True)
        rc = run_step(step)
        if rc != 0:
            print(f"FAILED: {step} (exit code {rc})")
            return rc
    print("\nAll steps finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
