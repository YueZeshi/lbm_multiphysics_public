"""Role: judge the 0.66 mm extrapolation point (P-66-T / P-66-X / P-66-B).

Callers: docs/design/acceptance_rescoping_2026-11-23.md section 8.7.6 (bands
    written before the leg produced any t > 0 sample) and audit 5.113.6 (why the
    particle mean alone must not be quoted).

What it prints
--------------
Readings for one grid, then the three pre-registered bands:

* P-66-T : |dTS_center| in 1.90-2.25 K  (point probe, the C7 observable)
* P-66-X : |dX| in 0.38-0.52 pp         (X = 1 - wood_S(t)/wood_S(t0))
* P-66-B : particle mean in 2.4-2.8 K and the temperature term, because the
           mean is contaminated by partial-cell volume bookkeeping (0.80 mm:
           +1.12 K temperature vs +1.55 K bookkeeping).

Bands are only evaluated at --grid 0.66; at 1.0 / 0.80 the same numbers are
printed so they can be checked against the audit tables.

Exit codes: 0 all bands inside, 1 a band outside, 2 NO TEETH.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "experiments"))

import particle_delta_decomp as pdd  # noqa: E402

no_teeth = pdd.no_teeth

BANDS = {"P-66-T": (1.90, 2.25), "P-66-X": (0.38, 0.52), "P-66-B": (2.40, 2.80)}


def sample(directory, name, t_want, tol):
    """Value of the CSV called name, nearest to t_want; NO TEETH when too far."""
    path = directory / (name + ".csv")
    if not path.exists():
        no_teeth("NO TEETH: missing " + str(path))
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split(",")
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except (IndexError, ValueError):
                continue
    if not rows:
        raise SystemExit("NO TEETH: " + path.name + " has no numeric rows")
    t, v = min(rows, key=lambda r: abs(r[0] - t_want))
    if abs(t - t_want) > tol:
        raise SystemExit(
            "NO TEETH: %s nearest t=%.4f s, %.4f s from %.2f"
            % (path.name, t, abs(t - t_want), t_want)
        )
    return v


def wood0(directory):
    """First sampled wood integral: X is measured against it, never against min()."""
    path = directory / "wood_S_global_integral.csv"
    if not path.exists():
        no_teeth("NO TEETH: missing " + str(path))
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split(",")
            try:
                return float(parts[1])
            except (IndexError, ValueError):
                continue
    raise SystemExit("NO TEETH: " + path.name + " has no numeric rows")


def verdict(name, value, band):
    lo, hi = band
    ok = lo <= value <= hi
    print("  %-8s %+8.3f   band [%.2f, %.2f]  %s"
          % (name, value, lo, hi, "INSIDE" if ok else "OUTSIDE"))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", type=float, default=0.66, help="dx in mm")
    ap.add_argument("--d3", required=True, help="3D sampling directory")
    ap.add_argument("--ax", required=True, help="ax sampling directory")
    ap.add_argument("--d3-ckpt", default=None, help="3D checkpoint dir for the decomposition")
    ap.add_argument("--ax-ckpt", default=None, help="ax checkpoint dir for the decomposition")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--dt", type=float, default=0.0025)
    args = ap.parse_args(argv)
    d3, ax = Path(args.d3), Path(args.ax)
    is_066 = abs(args.grid - 0.66) < 1e-9
    print("grid %.2f mm, t = %.2f s" % (args.grid, args.time))

    ts3 = sample(d3, "TS_center_point", args.time, args.tol)
    tsax = sample(ax, "TS_center_point", args.time, args.tol)
    w0_3, w0_a = wood0(d3), wood0(ax)
    w3 = sample(d3, "wood_S_global_integral", args.time, args.tol)
    wa = sample(ax, "wood_S_global_integral", args.time, args.tol)
    x3 = 100.0 * (1.0 - w3 / w0_3)
    xa = 100.0 * (1.0 - wa / w0_a)
    dts = tsax - ts3
    dx = xa - x3
    print("  TS_center  3d %.3f  ax %.3f  d %+.3f K" % (ts3, tsax, dts))
    print("  X [pct]    3d %.3f  ax %.3f  d %+.3f pp" % (x3, xa, dx))

    ok = True
    if is_066:
        print("  pre-registered bands (design doc 8.7.6):")
        ok &= verdict("P-66-T", abs(dts), BANDS["P-66-T"])
        ok &= verdict("P-66-X", abs(dx), BANDS["P-66-X"])

    if args.d3_ckpt and args.ax_ckpt:
        leg3 = (pdd.pick(Path(args.d3_ckpt), args.time, args.dt, args.tol),
                "3d", args.grid * 1e-3)
        legax = (pdd.pick(Path(args.ax_ckpt), args.time, args.dt, args.tol),
                 "ax", args.grid * 1e-3)
        print("  particle-mean decomposition:")
        temp_term, weight_term = pdd.decompose(
            "", leg3, legax, pdd.DEFAULT_BANDS, 0.0127, pdd.CENTRE)
        mean = temp_term + weight_term
        if is_066:
            ok &= verdict("P-66-B", mean, BANDS["P-66-B"])
            print("  temperature term %+.3f K, bookkeeping %+.3f K (quote both)"
                  % (temp_term, weight_term))
    elif is_066:
        print("  NOTE: no --d3-ckpt/--ax-ckpt, P-66-B not evaluated")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
