"""Compare the nu-basis parity leg against the axial-flow baseline (T879, 20 s).

The two legs are byte-identical configs except `flowProperties.viscosity.As`:
the baseline carries OpenFOAM's DYNAMIC As (1.67212e-06) read as a kinematic nu, while the
parity leg carries As/rho_g(879 K) = 4.30520e-06, i.e. the Sutherland polynomial the ax
reference actually integrates (README 7.25.21).

Question this answers: is the Sutherland-basis gap big enough to explain (or to need fixing
before) the 3D-vs-ax surface-temperature offset?  The answer lives in the delta column.

Usage:
    python scripts/experiments/compare_nu_basis_leg.py [--base DIR] [--parity DIR] [--times 5,10,15,20]

NO TEETH (exit 2): a missing CSV, or every field identical between the two legs (that would
mean the A/B never reached a state with a gradient).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

DEFAULT_BASE = "runs/park6_3d_2026-11-01_axial20/park6_T879_3d/T879"
DEFAULT_PARITY = "runs/park6_3d_2026-11-01_axial20_nu879/park6_T879_3d/T879"
FIELDS = ("TS_surface_point", "TS_center_point", "TF_surface_point")


def load(root: Path, name: str):
    f = root / f"{name}.csv"
    if not f.exists():
        print(f"NO TEETH: missing {f}", file=sys.stderr)
        raise SystemExit(2)
    rows = []
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("t "):
            continue
        rows.append([float(v) for v in line.replace(",", " ").split()])
    arr = np.asarray(rows, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        print(f"NO TEETH: {f} has no table", file=sys.stderr)
        raise SystemExit(2)
    return arr[:, 0], arr[:, 1]


def at(t, y, target):
    idx = int(np.argmin(np.abs(t - target)))
    return float(y[idx]), float(t[idx])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--parity", default=DEFAULT_PARITY)
    ap.add_argument("--times", default="5,10,15,20")
    args = ap.parse_args(argv)
    base, parity = Path(args.base), Path(args.parity)
    times = [float(v) for v in args.times.split(",") if v.strip()]

    changed = 0
    for name in FIELDS:
        tb, yb = load(base, name)
        tp, yp = load(parity, name)
        if not np.allclose(yb, yp):
            changed += 1
        print(f"\n{name} [K]")
        print(f"{'t':>6} {'baseline':>10} {'parity':>10} {'d':>8}")
        for t in times:
            if t > min(tb[-1], tp[-1]) + 1e-9:
                print(f"{t:6.1f} {'(out of window)':>30}")
                continue
            vb, _ = at(tb, yb, t)
            vp, _ = at(tp, yp, t)
            print(f"{t:6.1f} {vb:10.3f} {vp:10.3f} {vp - vb:+8.3f}")

    if changed == 0:
        print("NO TEETH: every field is identical in both legs", file=sys.stderr)
        return 2
    print(f"\nfields that moved: {changed}/{len(FIELDS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
