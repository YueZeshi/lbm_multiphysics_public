"""Independent 1D radial sanity check of the particle heat-up rate.

Why: the user suspects the ax run "reaches 800+ K within ten-odd minutes".  Both formats
carry the same physical books: band radiation absorbed within the top lambda = 1.5 mm at
gain = 1 - exp(-a_s * lambda) = 0.2366, and gas-solid exchange with
h*a = exchangeCoef * exchangeSurface = 2.0 * 1.0e5 W/(m^3 K).  This script solves the
spherical heat equation with exactly those two books (plus Fourier conduction with the
wood -> char property blend) and no other physics, so any solver arm that heats far
faster than this reference must be doing something extra.

References printed:
  * rad + exchange  (exchange bounded by the wall temperature: the most the pore gas can
                     be, since the gas is heated by the same wall)
  * rad only        (exponential-decay lower bound)
Compare with the archived solver arms at 10/30/50/150/300 s.
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_3d_vs_ax_park6 as cmp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
EVID = ROOT / "tests/docs/experiments/park6_3d_2026-11-01"

SIGMA = 5.670374419e-8
R = 0.0127
LAMBDA = 0.0015
A_S = 180.0
GAIN = 1.0 - math.exp(-A_S * LAMBDA)
EPS = 1.0
T0 = 305.0
TW = 879.0
RHOS = 630.0
HA = 2.0 * 1.0e5

ARMS = {
    "ax_campaign_6e10": "raw_sampling/ax_campaign_6e10/park6_T879/T879",
    "ax_narrow_1e7": "raw_sampling/ax_narrow_1e7_150s/park6_T879/T879",
    "ax_300s_1e7": "raw_sampling/ax_narrow_1e7_300s/park6_T879/T879",
    "3d_poly_150s": "raw_sampling/3d_w150poly/park6_T879_3d/T879",
    "3d_300s": "raw_sampling/3d_w300/park6_T879_3d/T879",
}


def props(T: float) -> tuple[float, float]:
    f = min(max((T - 420.0) / (700.0 - 420.0), 0.0), 1.0)
    return (1 - f) * 0.2046 + f * 0.0936, (1 - f) * 1800.0 + f * 1054.0


def solve(exchange: bool, n: int = 60, dt: float = 0.05, t_end: float = 300.0,
          top_fraction: float = 1.0, top_depth: float = 0.00125):
    rf = np.linspace(0.0, R, n + 1)
    rc = 0.5 * (rf[:-1] + rf[1:])
    vol = 4.0 * math.pi / 3.0 * (rf[1:] ** 3 - rf[:-1] ** 3)
    area = 4.0 * math.pi * rf ** 2
    T = np.full(n, T0)
    band = rc >= (R - LAMBDA)
    band_vol = vol[band].sum()
    top = band & (rc >= (R - top_depth))
    top_vol = vol[top].sum()
    rest_vol = vol[band & ~top].sum()
    hist: dict[int, float] = {0: T0}
    t = 0.0
    nxt = 1.0
    while t < t_end - 1e-9:
        k, cp = props(float(T[-1]))
        rho_cp = RHOS * cp
        T_ext = np.concatenate(([T[0]], T, [T[-1]]))
        r_ext = np.concatenate(([0.0], rc, [R]))
        q = -k * np.diff(T_ext) / np.diff(r_ext)  # faces 0..n (q[0]=0)
        flux = area * q
        dT = -(flux[1:] - flux[:-1]) / vol / rho_cp
        q_abs = GAIN * EPS * SIGMA * (TW ** 4 - T[-1] ** 4) * 4.0 * math.pi * R ** 2
        dT = dT.copy()
        if rest_vol > 0.0 and top_fraction < 1.0:
            dT[top] += q_abs * top_fraction / top_vol / rho_cp
            dT[band & ~top] += q_abs * (1.0 - top_fraction) / rest_vol / rho_cp
        else:
            dT[band] += q_abs / band_vol / rho_cp
        T = T + dt * dT
        if exchange:
            beta = HA / rho_cp * dt
            T = (T + beta * TW) / (1.0 + beta)
        t += dt
        if t + 1e-9 >= nxt:
            hist[int(round(nxt))] = float(T[-1])
            nxt += 1.0
    return hist


def arm_values(rel: str) -> dict[int, float]:
    d = EVID / rel
    if not d.is_dir():
        return {}
    t, v = cmp.read_csv(d / "TS_surface_point.csv")
    return {k: float(np.interp(k, t, v)) for k in (10, 30, 50, 150, 300) if k <= t.max()}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=None, help="write the arm-vs-reference table here")
    ap.add_argument("--times", default="10,30,50,150,300")
    ap.add_argument("--profiles", action="store_true", help="also print the deposit-profile sensitivity")
    args = ap.parse_args()
    args.times = [int(x) for x in args.times.split(",") if x.strip()]
    with_ex = solve(True)
    rad_only = solve(False)
    print(f"gain={GAIN:.4f}  h*a={HA:.1e} W/(m^3 K)  R={R} m  Tw={TW} K  band={LAMBDA} m")
    head = f"{'t[s]':>5} {'rad+exch':>9} {'rad only':>9}"
    for k in ARMS:
        head += f" {k:>18}"
    print(head)
    series = {k: arm_values(v) for k, v in ARMS.items()}
    rows = []
    for tt in args.times:
        row = f"{tt:>5} {with_ex.get(tt, float('nan')):9.1f} {rad_only.get(tt, float('nan')):9.1f}"
        for k in ARMS:
            val = series[k].get(tt)
            row += f" {val:18.1f}" if val is not None else f" {'-':>18}"
        print(row)
        rows.append([tt, with_ex.get(tt), rad_only.get(tt)] + [series[k].get(tt) for k in ARMS])
    if args.profiles:
        print()
        print("沉积剖面敏感性（总功率相同，只改顶部 1.25 mm 内的份额；rad only 参考）：")
        print(f"{'top_share':>10} {'Tsurf@10s':>10} {'Tsurf@30s':>10} {'Tsurf@50s':>10}")
        for share in (0.6521, 0.7871, 0.8742, 1.0):
            h = solve(False, top_fraction=share)
            print(f"{share:10.4f} {h.get(10, float('nan')):10.1f} {h.get(30, float('nan')):10.1f} {h.get(50, float('nan')):10.1f}")
    if args.csv:
        import csv as _csv
        out = pathlib.Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["t_s", "ref_rad_plus_exchange_K", "ref_rad_only_K"]
                       + [f"{k}_TS_surface_K" for k in ARMS])
            w.writerows(rows)
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
