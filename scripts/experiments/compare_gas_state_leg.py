"""Compare two 3D legs that differ only in ``gasState`` / ``pressureEvolution``.

Role: read the two runs' point and global-integral CSVs and report the difference
      at a fixed set of times, so "does the rho_g(T) conversion of the pyrolysis
      gas source move the surface temperature?" is answered by numbers, not by
      the size of the config difference.
Callers: ``python scripts/experiments/compare_gas_state_leg.py [--base DIR]
         [--gas DIR] [--times 25 30 35 40]``. Exits 2 (NO TEETH) when the two
         legs are bit-identical (then the fixture is not exercising the change)
         or when a CSV is missing.

The legs are the pair built for README 7.25.23:
  runs/park6_3d_2026-11-01_axial40_base/park6_T879_3d/T879
  runs/park6_3d_2026-11-01_axial40_gas/park6_T879_3d/T879
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / "runs/park6_3d_2026-11-01_axial40_base/park6_T879_3d/T879"
DEFAULT_GAS = ROOT / "runs/park6_3d_2026-11-01_axial40_gas/park6_T879_3d/T879"

SERIES = (
    "TS_surface_point",
    "TS_center_point",
    "TF_surface_point",
    "TF_center_point",
    "wood_S_global_integral",
    "tar_S_global_integral",
    "syngas_S_global_integral",
)


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (time, value) for one sampler CSV (header line starts with '#')."""
    if not path.exists():
        raise SystemExit(f"NO TEETH: missing {path}")
    rows = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [ln for ln in rows if not ln.lstrip().startswith("#")]
    if len(rows) < 2:
        raise SystemExit(f"NO TEETH: {path} has no data rows")
    data = np.array([[float(x) for x in ln.split(",")[:2]] for ln in rows[1:]])
    return data[:, 0], data[:, 1]


def at(t: np.ndarray, v: np.ndarray, when: float) -> float:
    return float(v[int(np.argmin(np.abs(t - when)))])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--gas", type=Path, default=DEFAULT_GAS)
    ap.add_argument("--times", type=float, nargs="+", default=[25.0, 30.0, 35.0, 40.0])
    args = ap.parse_args(argv)

    if not args.base.is_dir() or not args.gas.is_dir():
        print(f"NO TEETH: run directory missing ({args.base} / {args.gas})")
        return 2

    print(f"base: {args.base}")
    print(f"gas : {args.gas}")
    identical = True
    for name in SERIES:
        tb, vb = load(args.base / f"{name}.csv")
        tg, vg = load(args.gas / f"{name}.csv")
        print(f"\n{name}")
        print("  t [s]   " + " ".join(f"{t:>10.0f}" for t in args.times))
        print("  base    " + " ".join(f"{at(tb, vb, t):>10.4f}" for t in args.times))
        print("  gas     " + " ".join(f"{at(tg, vg, t):>10.4f}" for t in args.times))
        deltas = [at(tg, vg, t) - at(tb, vb, t) for t in args.times]
        print("  delta   " + " ".join(f"{d:>+10.4f}" for d in deltas))
        if any(abs(d) > 1e-9 for d in deltas):
            identical = False

    if identical:
        print(
            "\nNO TEETH: the two legs are bit-identical at every sampled time — "
            "the gasState switch did not reach the fields (check that the run "
            "window contains a reaction, README 7.25.17 puts ignition at ~22.5 s)."
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
