#!/usr/bin/env python
"""Judge the pre-registered OI-42 pricing points (P-OI42-1..4) mechanically.

Role:
    Compares the gain-raised 3-D leg (bandPasses 3.25 -> 40.0, effective band gain 0.99998)
    against the registered analytic baseline at t = 150 s and prints the four verdicts fixed
    in design section 8.16 before the leg started.  Nothing here may be re-tuned after the
    reading: the bands below are transcribed from that section.
Callers:
    Offline judgement only; nothing in src/ imports it.  Readings land in
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (section 5.141 and later).

    P-OI42-1  TS_surface in [690, 745] K and >= baseline + 35 K
    P-OI42-2  X_mass >= 20 per cent (< 18 means the area factor is not the lever)
    P-OI42-3  TS_center in [495, 535] K
    P-OI42-4  sum(rad*dx^2) = 2.0268e-03 m^2 (+-1 per cent) and P_rad ratio 1.712 (+-2 per cent)

Usage:

    python scripts/experiments/oi42_judge.py \
        --leg runs/_oi42g1/T783 --leg-ckpt runs/_oi42g1/ckpt \
        --base runs/_an783/T783 --base-ckpt runs/_an783/ckpt \
        --time 150 --dx 1.0e-3 --dt 0.0025
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solid_power_parts as spp  # noqa: E402

AREA_EXPECTED = 2.0268e-03
AREA_TOL = 0.01
RATIO_EXPECTED = 1.712
RATIO_TOL = 0.02
P1_LO, P1_HI, P1_GAIN = 690.0, 745.0, 35.0
P2_PASS, P2_FLOOR = 20.0, 18.0
P3_LO, P3_HI = 495.0, 535.0
FRAME_RE = re.compile(r"step_(\d+)\.npz$")


def no_teeth(msg):
    print("NO TEETH: %s" % msg)
    raise SystemExit(2)


def read_series(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.lower().startswith("t ("):
                continue
            parts = [p for p in line.replace(",", " ").split() if p]
            if len(parts) < 2:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    if not rows:
        no_teeth("%s has no numeric rows" % path)
    return rows


def at_time(rows, t_target, tol, what):
    best = min(rows, key=lambda r: abs(r[0] - t_target))
    if abs(best[0] - t_target) > tol:
        no_teeth("%s: no sample within %.2f s of %.2f (nearest %.3f)"
                 % (what, tol, t_target, best[0]))
    return best
def solid_mass(path, t_target, tol):
    """Return (t, sum) of the wood + char + intermediate integrals in kg."""
    total = None
    t_out = None
    for name in ("wood", "char", "intermediate"):
        p = os.path.join(path, "%s_S_global_integral.csv" % name)
        if not os.path.exists(p):
            no_teeth("%s is missing" % p)
        rows = read_series(p)
        t, v = at_time(rows, t_target, tol, os.path.basename(p))
        total = v if total is None else total + v
        t_out = t
    return t_out, total


def frame_at(ckpt_dir, t_target, dt, tol):
    best = None
    for p in glob.glob(os.path.join(ckpt_dir, "step_*.npz")):
        m = FRAME_RE.search(os.path.basename(p))
        if not m:
            continue
        t = int(m.group(1)) * dt
        if best is None or abs(t - t_target) < abs(best[0] - t_target):
            best = (t, p)
    if best is None:
        no_teeth("%s has no step frame" % ckpt_dir)
    if abs(best[0] - t_target) > max(tol, dt):
        no_teeth("%s: nearest frame is t=%.3f, target %.2f" % (ckpt_dir, best[0], t_target))
    return best[1]


def leg_readings(samples, ckpt, t_target, tol, dt, dx):
    ts_path = os.path.join(samples, "TS_surface_point.csv")
    tc_path = os.path.join(samples, "TS_center_point.csv")
    for p in (ts_path, tc_path):
        if not os.path.exists(p):
            no_teeth("%s is missing" % p)
    t_s, ts_surface = at_time(read_series(ts_path), t_target, tol, "TS_surface_point.csv")
    t_c, ts_center = at_time(read_series(tc_path), t_target, tol, "TS_center_point.csv")
    t_m, mass = solid_mass(samples, t_target, tol)
    _, mass0 = solid_mass(samples, 0.0, max(tol, dt))
    if mass0 <= 0.0:
        no_teeth("%s has zero initial solid mass" % samples)
    path = frame_at(ckpt, t_target, dt, tol)
    d = np.load(path, allow_pickle=False)
    rad = np.asarray(d["TS_radiation_surface"], dtype=float)
    area = float(rad.sum() * dx * dx)
    parts = spp.parts(path, "3d", dx, None)
    return {"t_frame": float(d["t"]), "t_surface": t_s, "ts_surface": ts_surface,
            "t_center": t_c, "ts_center": ts_center, "t_mass": t_m, "mass": mass,
            "x_mass": 100.0 * (1.0 - mass / mass0), "area": area,
            "P_rad": float(parts["P_rad"]), "frame": os.path.basename(path)}
def verdict(name, ok, detail):
    print("%-11s %s  %s" % (name, "PASS" if ok else "FAIL", detail))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="judge the OI-42 pricing points")
    ap.add_argument("--leg", default="runs/_oi42g1/T783", help="sampling dir of the priced leg")
    ap.add_argument("--leg-ckpt", default="runs/_oi42g1/ckpt")
    ap.add_argument("--base", default="runs/_an783/T783", help="sampling dir of the baseline")
    ap.add_argument("--base-ckpt", default="runs/_an783/ckpt")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--dt", type=float, default=0.0025)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    args = ap.parse_args(argv)

    for p in (args.leg, args.base):
        if not os.path.isdir(p):
            no_teeth("%s is not a directory" % p)
    new = leg_readings(args.leg, args.leg_ckpt, args.time, args.tol, args.dt, args.dx)
    base = leg_readings(args.base, args.base_ckpt, args.time, args.tol, args.dt, args.dx)

    print("leg  %-22s frame=%s t=%.4f" % (args.leg, new["frame"], new["t_frame"]))
    print("base %-22s frame=%s t=%.4f" % (args.base, base["frame"], base["t_frame"]))
    print("")
    print("| quantity | base | priced | delta |")
    print("|---|---|---|---|")
    print("| TS_surface [K] | %.3f | %.3f | %+0.3f |"
          % (base["ts_surface"], new["ts_surface"], new["ts_surface"] - base["ts_surface"]))
    print("| TS_center [K] | %.3f | %.3f | %+0.3f |"
          % (base["ts_center"], new["ts_center"], new["ts_center"] - base["ts_center"]))
    print("| X_mass [per cent] | %.3f | %.3f | %+0.3f |"
          % (base["x_mass"], new["x_mass"], new["x_mass"] - base["x_mass"]))
    print("| P_rad [W] | %.4f | %.4f | %+0.4f |"
          % (base["P_rad"], new["P_rad"], new["P_rad"] - base["P_rad"]))
    print("| sum(rad*dx^2) [m^2] | %.6e | %.6e | %+.4f pct |"
          % (base["area"], new["area"], 100.0 * (new["area"] / base["area"] - 1.0)))
    print("")

    gain = new["ts_surface"] - base["ts_surface"]
    p1 = verdict("P-OI42-1", P1_LO <= new["ts_surface"] <= P1_HI and gain >= P1_GAIN,
                 "TS_surface %.3f K in [%.0f, %.0f], gain %+.3f K (needs >= +%.0f K)"
                 % (new["ts_surface"], P1_LO, P1_HI, gain, P1_GAIN))
    p2 = verdict("P-OI42-2", new["x_mass"] >= P2_PASS,
                 "X_mass %.3f pct (needs >= %.1f; < %.1f means not the lever)"
                 % (new["x_mass"], P2_PASS, P2_FLOOR))
    p3 = verdict("P-OI42-3", P3_LO <= new["ts_center"] <= P3_HI,
                 "TS_center %.3f K in [%.0f, %.0f]" % (new["ts_center"], P3_LO, P3_HI))
    area_ok = abs(new["area"] / AREA_EXPECTED - 1.0) <= AREA_TOL
    ratio = new["P_rad"] / base["P_rad"] if base["P_rad"] else float("nan")
    ratio_ok = abs(ratio / RATIO_EXPECTED - 1.0) <= RATIO_TOL
    p4 = verdict("P-OI42-4", area_ok and ratio_ok,
                 "area %.6e vs %.6e (%+.2f pct, tol %.1f); P_rad ratio %.4f vs %.3f (tol %.0f pct)"
                 % (new["area"], AREA_EXPECTED, 100.0 * (new["area"] / AREA_EXPECTED - 1.0),
                    100.0 * AREA_TOL, ratio, RATIO_EXPECTED, 100.0 * RATIO_TOL))
    print("")
    if new["ts_surface"] < P1_LO:
        print("NOTE: surface below the band floor: the area factor is not the main cause;")
        print("      look next at gas-side exchange and through-flow (design 8.16).")
    elif new["ts_surface"] > P1_HI:
        print("NOTE: surface above the band ceiling: the solid-sink estimate was wrong,")
        print("      so the pricing is void.")
    allpass = p1 and p2 and p3 and p4
    print("VERDICT: %s" % ("PASS" if allpass else "FAIL"))
    return 0 if allpass else 1


if __name__ == "__main__":
    sys.exit(main())
