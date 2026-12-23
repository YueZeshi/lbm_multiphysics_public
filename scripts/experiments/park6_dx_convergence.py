"""Mesh-convergence report for the park6 legs: values, local slopes, fitted order.

Role:
    Offline reader. For one series (center/surface temperature, conversion) it
    reports every leg as ``(dx, value)``, the local slope ``dvalue/ddx`` between
    neighbouring meshes, a fitted convergence order ``p`` (three or more points)
    and the extrapolated ``dx -> 0`` limit. It exists because the acceptance
    battery judges a CROSS-MESH chord (ax at 1.0 mm against 3D at 0.8 mm), and a
    chord says nothing about whether the two formats converge to the SAME limit:
    a crossing at 0.8 mm is not convergence.
Callers:
    scripts/experiments/lbm3d_acceptance.py (same sampling CSV layout),
    humans reading docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md.

Reads the per-run sampling CSV (two header rows: a "#,LBM simulation" banner and
the ``t (s),<name>`` column line), takes the sample nearest ``--t`` and reports.
Exit codes: 0 = report written, 2 = NO TEETH (missing legs, mixed sample times,
non-positive dx), 1 = not enough legs for the requested fit.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

SERIES = (
    ("TS_center", "TS_center_point"),
    ("TS_surface", "TS_surface_point"),
    ("TF_center", "TF_center_point"),
    ("TF_surface", "TF_surface_point"),
)
T_TOL = 1e-3
#: Plausible band for a fitted convergence order. Outside it the three-point fit is
#: telling us about the data scatter, not about an asymptotic error term.
ORDER_MIN, ORDER_MAX = 0.5, 3.0
#: Below these, a reversal between neighbouring meshes is rounding noise, not a signal.
#: Same floors as the acceptance reporter's flip floor: 0.05 K and 0.01 pp.
NOISE_FLOOR = {
    "TS_center": 0.05,
    "TF_center": 0.05,
    "TS_surface": 0.05,
    "TF_surface": 0.05,
    "X_pct": 0.01,
}


def read_csv(path):
    data = np.genfromtxt(path, delimiter=",", skip_header=2)
    if data.ndim != 2 or data.shape[1] < 2 or data.size == 0:
        raise ValueError(f"{path}: expected at least two columns of numbers")
    return data


def find_csv(run_dir, stem):
    hits = sorted(Path(run_dir).rglob(f"{stem}.csv"))
    if not hits:
        raise FileNotFoundError(f"{run_dir}: no {stem}.csv below it")
    return hits[0]


def sample(run_dir, stem, t_target):
    data = read_csv(find_csv(run_dir, stem))
    t, v = data[:, 0], data[:, 1]
    k = int(np.argmin(np.abs(t - t_target)))
    return float(t[k]), float(v[k])


def leg_values(run_dir, t_target):
    out = {}
    for label, stem in SERIES:
        t_used, value = sample(run_dir, stem, t_target)
        if abs(t_used - t_target) > T_TOL:
            raise ValueError(
                f"{run_dir}: {label} sampled at t={t_used:g} s, the report asks for "
                f"{t_target:g} s -- the leg is not finished")
        out[label] = value
    t_used, wood = sample(run_dir, "wood_S_global_integral", t_target)
    t0_wood = float(read_csv(find_csv(run_dir, "wood_S_global_integral"))[0, 1])
    out["X_pct"] = 100.0 * (1.0 - wood / t0_wood)
    return out


def parse_leg(text):
    """LABEL=DIR@DX_MM  ->  (label, dir, dx_mm)."""
    label, rest = text.split("=", 1)
    if "@" not in rest:
        raise SystemExit(f"--leg {text}: expected LABEL=DIR@DX_MM")
    run_dir, dx = rest.rsplit("@", 1)
    dx_mm = float(dx)
    if dx_mm <= 0.0:
        raise SystemExit(f"--leg {text}: dx must be positive")
    return label.strip(), run_dir.strip(), dx_mm


def fit_order(dx_mm, values):
    """Solve (v0-v1)/(v1-v2) = (d0^p-d1^p)/(d1^p-d2^p) for p on three points."""
    d0, d1, d2 = dx_mm
    v0, v1, v2 = values
    num, den = v0 - v1, v1 - v2
    if abs(den) < 1e-12:
        return None
    ratio = num / den
    lo, hi = 0.05, 6.0
    for _ in range(200):
        p = 0.5 * (lo + hi)
        f = (d0**p - d1**p) / (d1**p - d2**p)
        if f > ratio:
            lo = p
        else:
            hi = p
    return 0.5 * (lo + hi)


def extrapolate(dx_mm, values, order):
    """Least-squares limit of v = v0 + c*dx^p (p fixed)."""
    a = np.vstack([np.ones(len(dx_mm)), np.power(np.asarray(dx_mm, float), order)]).T
    sol, *_ = np.linalg.lstsq(a, np.asarray(values, float), rcond=None)
    return float(sol[0]), float(sol[1])


def monotonicity(rows, floor):
    """First sign reversal of value along dx as (k, (dx...), (value...), (delta, delta)).

    rows are sorted by dx, so a smooth discretisation error moves the value in one
    direction as dx shrinks. A reversal bigger than the noise floor means the legs do not
    describe one error term: no order and no limit can be read out of them (audit 5.22,
    where ax at 0.9 mm sits above both its 0.8 and its 1.0 mm neighbour).
    """
    for k in range(len(rows) - 2):
        v0, v1, v2 = rows[k][1], rows[k + 1][1], rows[k + 2][1]
        d0, d1 = v0 - v1, v1 - v2
        if d0 * d1 < 0.0 and min(abs(d0), abs(d1)) > floor:
            return k, tuple(r[0] for r in rows[k:k + 3]), (v0, v1, v2), (d0, d1)
    return None


def report(rows, series, order_override, extr):
    lines = [f"series {series}", "  dx[mm]        value"]
    for dx_mm, value, label in rows:
        lines.append(f"  {dx_mm:8.3f}  {value:14.6f}   {label}")
    if len(rows) < 2:
        lines.append("  (one leg only: no slope)")
        return "\n".join(lines), None, None
    for (d0, v0, _), (d1, v1, _) in zip(rows, rows[1:]):
        slope = (v0 - v1) / (d1 - d0)
        lines.append(f"  slope {d0:.3f}->{d1:.3f}: {slope:+12.4f} per mm")
    reversal = monotonicity(rows, NOISE_FLOOR.get(series, 0.05)) if len(rows) >= 3 else None
    if reversal is not None:
        k, (da, db, dc), (va, vb, vc), (dab, dbc) = reversal
        lines.append(
            "  NON-MONOTONIC: dx=%.3f mm reads %.4f, which is %+.4f from dx=%.3f mm (%.4f) and"
            " %+.4f from dx=%.3f mm (%.4f) -- the legs do not describe one error term, so no"
            " order and no limit are reported"
            % (db, vb, dab, da, va, dbc, dc, vc))
        return "\n".join(lines), None, None
    order = order_override
    if order is None:
        if len(rows) >= 3:
            order = fit_order([r[0] for r in rows], [r[1] for r in rows])
            if order is not None:
                lines.append(f"  fitted order p = {order:.3f}")
        else:
            lines.append("  (two legs only: order not identifiable; --order fixes one)")
    # Three points pin p exactly, so a fitted p is a statement about the DATA, not
    # a measurement: neighbouring series on the same legs give p = 0.05 .. 3.05
    # (TF_surface .. X_pct). Print the number, but never sell it as the order.
    if order is not None and not (ORDER_MIN <= order <= ORDER_MAX):
        lines.append(f"  order p={order:.2f} is outside [{ORDER_MIN:g}, {ORDER_MAX:g}]: "
                     "the three points disagree with any single error term")
        order = None
    # The mesh window is what makes a limit credible, and it is tiny here
    # (0.66..1.0 mm = 1.5x). Extrapolating that to dx=0 moves the value by more
    # than the whole span, so the number is a bracket, not a limit: opt-in only.
    limit = None
    if order is not None and extr:
        limit, c = extrapolate([r[0] for r in rows], [r[1] for r in rows], order)
        lines.append(f"  limit dx->0 (p={order:.2f}) = {limit:.4f}   (c = {c:+.4f})")
    elif order is not None:
        lines.append("  (limit suppressed: pass --extrapolate; the window "
                     f"{rows[0][0]:.2f}..{rows[-1][0]:.2f} mm is too narrow to "
                     "land a value at dx=0)")
    return "\n".join(lines), order, limit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", default=[], required=True,
                    metavar="LABEL=DIR@DX_MM",
                    help="one leg; repeat for each mesh point")
    ap.add_argument("--t", type=float, default=150.0, help="sample time in s")
    ap.add_argument("--order", type=float, default=None,
                    help="fix the convergence order instead of fitting it")
    ap.add_argument("--extrapolate", action="store_true",
                    help="also print the dx->0 limit (a bracket: the mesh window is narrow)")
    args = ap.parse_args(argv)

    legs = [parse_leg(x) for x in args.leg]
    dxx = [dx for _, _, dx in legs]
    if len(set(dxx)) != len(dxx):
        raise SystemExit("NO TEETH: two legs share the same dx")

    table = {}
    for label, run_dir, dx_mm in legs:
        table[label] = (dx_mm, leg_values(run_dir, args.t))

    out = []
    for name, _ in list(SERIES) + [("X_pct", None)]:
        rows = sorted((dx, table[lb][1][name], lb) for lb, (dx, _) in table.items())
        text, order, limit = report(rows, name, args.order, args.extrapolate)
        out.append(text)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
