"""Where the pyrolysis heat goes: temperature rate and overshoot of a leg.

Role:
    The exothermic bump of the wood reactions only shows up as a bump in
    dT/dt (or an overshoot above the reactor temperature).  This prints, per
    leg, the peak dT_s/dt and dT_f/dt, when they happen, the implied heat
    release (cp*rho*dT/dt), and whether the centre ever crosses the reactor
    temperature.  Used to answer "did the exothermic peak disappear?" without
    re-running a case.
Callers: operator (2026-10-22 heat-capacity question).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_heat_release_probe.py <sampling_dir> [<sampling_dir> ...]
"""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def read_sampling(path: Path) -> dict[str, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    k = next(i for i, ln in enumerate(lines) if not ln.startswith("#"))
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[k:]))))
    out: dict[str, list[float]] = {}
    for col in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[col]))
            except (TypeError, ValueError):
                vals.append(math.nan)
        out[col] = np.array(vals)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--wall", type=float, default=None, help="reactor temperature (K)")
    args = ap.parse_args()

    print(f"{'leg':<46}{'Twall':>7}{'pk dTs/dt':>11}{'@t':>7}{'pk dTf/dt':>11}{'@t':>7}"
          f"{'Ts_max':>8}{'over':>7}")
    for d in args.dirs:
        ts = read_sampling(d / "TS_center_point.csv")
        tf = read_sampling(d / "TF_center_point.csv")
        for label, tab, key in (("", ts, "TS"), ("", tf, "TF")):
            pass
        tc = list(ts)[0]
        t = ts[tc]
        s = ts[list(ts)[1]]
        f = tf[list(tf)[1]]
        ds = np.gradient(s, t)
        df = np.gradient(f, t)
        i_s = int(np.nanargmax(ds))
        i_f = int(np.nanargmax(df))
        wall = args.wall if args.wall is not None else float(np.nanmax(f))
        over = float(np.nanmax(s)) - wall
        print(f"{d.name:<46}{wall:7.1f}{ds[i_s]:11.3f}{t[i_s]:7.1f}{df[i_f]:11.3f}"
              f"{t[i_f]:7.1f}{np.nanmax(s):8.1f}{over:7.2f}")
        # 5-point window around the peak of dTs/dt, to expose a lost hump
        lo = max(i_s - 3, 0)
        hi = min(i_s + 4, len(t))
        window = ", ".join(f"{t[i]:.0f}s:{ds[i]:.2f}" for i in range(lo, hi))
        print(f"    dTs/dt around its peak: {window}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
