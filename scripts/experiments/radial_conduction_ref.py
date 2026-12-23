"""Role: 1-D radial conduction reference for the park6 particle (audit 5.252).

Callers: humans and the acceptance campaign; design 8.76.32.2 pre-registers
    P-RC1..P-RC3 against the numbers this prints. Not imported by src/.

What it answers: with the parity conductivity and the measured surface history,
what does pure radial conduction alone predict for the centre temperature at
150 s?  If that lands on the measured 530 K, then both our solver and of3d
over-heat the core and the excess is a channel or numerical diffusion, not a
property or geometry error.

Infinite cylinder, radius R, initial T0, Dirichlet surface T_s(t), implicit
Euler in time, finite volume in r with cell centres at (i+0.5) dr.
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

R_DEFAULT = 0.0127
T0_DEFAULT = 305.0
K_DEFAULT = 0.2046
CP_DEFAULT = 1800.0
RHO_DEFAULT = 630.0


def read_series(path, col):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                continue  # header row
            if len(vals) <= col:
                continue
            rows.append((vals[0], vals[col]))
    return rows


def interp(rows, t):
    if t <= rows[0][0]:
        return rows[0][1]
    if t >= rows[-1][0]:
        return rows[-1][1]
    lo, hi = 0, len(rows) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if rows[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    t0, v0 = rows[lo]
    t1, v1 = rows[hi]
    if t1 == t0:
        return v0
    return v0 + (v1 - v0) * (t - t0) / (t1 - t0)


def solve(series, t_end, n_cell=200, dt=0.5, radius=R_DEFAULT, alpha=None, cap_series=None):
    """Return (times, centre, energy_in, energy_stored) arrays.

    cap_series, when given, is [(t, factor)] and multiplies the heat capacity: the
    diffusion coefficient for that step becomes alpha / factor (design 8.76.32.4).
    """
    if alpha is None:
        alpha = K_DEFAULT / (RHO_DEFAULT * CP_DEFAULT)
    dr = radius / n_cell
    i = np.arange(n_cell, dtype=float)
    denom = (i + 0.5) * dr * dr
    lo = -dt * alpha * i / denom
    di = 1.0 + dt * alpha * (2.0 * i + 1.0) / denom
    up = -dt * alpha * (i + 1.0) / denom
    up[-1] = 0.0
    # Ghost-node Dirichlet at R + 0.5 dr: the surface link is one full cell
    # apart (not half), which is what makes the series solution match at 0.6 %.
    surf = dt * alpha * n_cell / denom[-1]

    temp = np.full(n_cell, T0_DEFAULT)
    times = [0.0]
    centres = [T0_DEFAULT]
    e_in = [0.0]
    vol = 2.0 * math.pi * (i + 0.5) * dr * dr
    cap = RHO_DEFAULT * CP_DEFAULT * vol
    e_st = [0.0]
    t = 0.0
    n_step = round(t_end / dt)
    for _ in range(n_step):
        t_next = t + dt
        ts = interp(series, t_next)
        a_step = alpha if not cap_series else alpha / interp(cap_series, t_next)
        if cap_series:
            di_step = 1.0 + dt * a_step * (2.0 * i + 1.0) / denom
            lo_step = -dt * a_step * i / denom
            up_step = -dt * a_step * (i + 1.0) / denom
            up_step[-1] = 0.0
            surf_step = dt * a_step * n_cell / denom[-1]
        else:
            di_step, lo_step, up_step, surf_step = di, lo, up, surf
        rhs = temp.copy()
        rhs[-1] += surf_step * ts
        # Thomas algorithm
        cp = np.array(up_step, dtype=float)
        dp = np.array(rhs, dtype=float)
        bp = np.array(di_step, dtype=float)
        for k in range(1, n_cell):
            m = lo_step[k] / bp[k - 1]
            bp[k] -= m * cp[k - 1]
            dp[k] -= m * dp[k - 1]
        x = np.empty(n_cell)
        x[-1] = dp[-1] / bp[-1]
        for k in range(n_cell - 2, -1, -1):
            x[k] = (dp[k] - cp[k] * x[k + 1]) / bp[k]
        flux = 2.0 * math.pi * K_DEFAULT * n_cell * (ts - x[-1])
        e_in.append(e_in[-1] + flux * dt)
        temp = x
        t = t_next
        times.append(t)
        centres.append(float(temp[0]))
        e_st.append(float(np.dot(cap, temp - T0_DEFAULT)))
    return (np.array(times), np.array(centres), np.array(e_in), np.array(e_st))


def analytic_centre(fo, n_term=60):
    """Centre temperature of a cylinder, constant surface step, unit amplitude."""
    from scipy.special import j0, j1

    total = 0.0
    for n in range(1, n_term + 1):
        # zeros of J0 by Newton from a good initial guess
        guess = (n - 0.25) * math.pi
        lam = guess
        for _ in range(30):
            f = j0(lam)
            df = -j1(lam)
            if df == 0.0:
                break
            step = f / df
            lam -= step
            if abs(step) < 1e-14:
                break
        total += math.exp(-lam * lam * fo) / (lam * j1(lam))
    return 1.0 - 2.0 * total


def teeth(n_cell=200, dt=0.5):
    """Self-checks. Returns (ok, lines)."""
    lines = []
    ok = True
    # (1) constant surface step against the analytic Bessel series
    radius = R_DEFAULT
    alpha = K_DEFAULT / (RHO_DEFAULT * CP_DEFAULT)
    for fo in (0.2, 0.5, 1.0):
        t_end = fo * radius * radius / alpha
        series = [(0.0, 305.0), (t_end * 2.0, 805.0)]
        # step at t=0: overwrite the ramp by a piecewise constant
        series = [(0.0, 805.0), (t_end * 2.0, 805.0)]
        _, c, _, _ = solve(series, t_end, n_cell=n_cell, dt=dt)
        got = (c[-1] - 305.0) / (805.0 - 305.0)
        want = analytic_centre(fo)
        rel = abs(got - want) / max(abs(want), 1e-9)
        lines.append(f"fo={fo:.2f} centre theta numeric={got:.5f} analytic={want:.5f} rel={rel:.2e}")
        if rel > 0.01:
            ok = False
    # (2) energy: boundary flux integral == stored energy change
    t_end = 60.0
    series = [(0.0, 305.0), (10.0, 700.0), (t_end, 826.0)]
    _, _, e_in, e_st = solve(series, t_end, n_cell=n_cell, dt=dt)
    drift = abs(e_in[-1] - e_st[-1]) / max(abs(e_st[-1]), 1e-12)
    lines.append(f"energy: flux_in={e_in[-1]:.6e} stored={e_st[-1]:.6e} rel={drift:.2e}")
    if drift > 1e-3:
        ok = False
    # (3) grid and time-step convergence at 150 s on the measured history
    base = None
    for n_cell2, dt2 in ((100, 1.0), (200, 0.5), (400, 0.25)):
        series = [(0.0, 305.0), (150.0, 826.0)]
        _, c, _, _ = solve(series, 150.0, n_cell=n_cell2, dt=dt2)
        if base is None:
            base = c[-1]
            lines.append(f"convergence base n={n_cell2} dt={dt2:.2f} centre={c[-1]:.3f} K")
        else:
            d = abs(c[-1] - base)
            lines.append(f"  n={n_cell2} dt={dt2:.2f} centre={c[-1]:.3f} K delta={d:.3f}")
            if d > 2.0:
                ok = False
    return ok, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="1-D radial conduction reference")
    ap.add_argument("--measured", default="data/reference/park_macro_tga/879K/experiment/temperature_park.csv")
    ap.add_argument("--measured-col", type=int, default=1, help="column index of the surface temperature")
    ap.add_argument("--ours", default="", help="a leg root holding TS_surface_point.csv")
    ap.add_argument("--t-end", type=float, default=150.0)
    ap.add_argument("--n-cell", type=int, default=200)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--k", type=float, default=K_DEFAULT, help="solid conductivity [W/(m K)]")
    ap.add_argument("--cp", type=float, default=CP_DEFAULT, help="solid specific heat [J/(kg K)]")
    ap.add_argument("--rho", type=float, default=RHO_DEFAULT, help="solid density [kg/m3]")
    ap.add_argument("--capacity-csv", default="", help="t,factor rows scaling the heat capacity over time")
    args = ap.parse_args(argv)

    ok, lines = teeth(args.n_cell, args.dt)
    for line in lines:
        print(line)
    if not ok:
        print("NO TEETH: self-check failed, refusing to print results")
        return 1

    try:
        meas = read_series(args.measured, args.measured_col)
    except OSError as exc:
        print(f"NO TEETH: cannot read {args.measured} ({exc})")
        return 1
    if len(meas) < 10:
        print(f"NO TEETH: only {len(meas)} rows in {args.measured}")
        return 1
    print(f"measured surface series: {len(meas)} rows, {meas[0][0]:.1f}..{meas[-1][0]:.1f} s")

    alpha = args.k / (args.rho * args.cp)
    print(f"properties: k={args.k:.4f} cp={args.cp:.1f} rho={args.rho:.1f} alpha={alpha:.4e} m2/s")
    print(f"R={R_DEFAULT:.4f} m  Fo(150 s)={alpha * args.t_end / (R_DEFAULT * R_DEFAULT):.4f}")

    cap_series = None
    if args.capacity_csv:
        cap_series = read_series(args.capacity_csv, 1)
        if len(cap_series) < 2:
            print(f"NO TEETH: only {len(cap_series)} capacity rows in {args.capacity_csv}")
            return 1
        print(f"capacity history: {len(cap_series)} rows, factor {cap_series[0][1]:.4f} -> {cap_series[-1][1]:.4f}")

    arms = [("measured-surface", meas)]
    if args.ours:
        import os

        path = os.path.join(args.ours, "TS_surface_point.csv")
        ours = read_series(path, 1)
        if len(ours) < 10:
            print(f"NO TEETH: only {len(ours)} rows in {path}")
            return 1
        arms.append(("our-surface", ours))

    for name, series in arms:
        _, centre, _, _ = solve(series, args.t_end, n_cell=args.n_cell, dt=args.dt, alpha=alpha,
                                cap_series=cap_series)
        print(f"{name:<16s} centre(150 s) = {centre[-1]:.3f} K   T_s(150 s) = {interp(series, args.t_end):.3f} K")
    return 0


if __name__ == "__main__":
    sys.exit(main())
