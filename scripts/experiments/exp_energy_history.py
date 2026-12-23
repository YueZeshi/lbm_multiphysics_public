"""Energy history against the measurement (audit 5.238).

Role:
    Turn the measured surface/centre curve into an implied volume-average temperature, hence an
    implied stored sensible energy, and compare it with the energy a leg actually holds.
Callers:
    Manual instrument for the acceptance audit; prints one row per checkpoint frame.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

SOURCE_T = 305.0
CP_OF = {"wood": 1800.0, "intermediate": 1054.0, "char": 1054.0}


def read_cols(path: Path, ncol: int) -> list[np.ndarray]:
    """Read a sampler CSV: skip banner and header lines, return the first ncol columns."""
    rows = []
    with io.open(path, encoding="utf-8", newline="") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < ncol:
                continue
            try:
                rows.append([float(p) for p in parts[:ncol]])
            except ValueError:
                continue
    if not rows:
        raise SystemExit("NO TEETH: no numeric rows in %s" % path)
    arr = np.array(rows, dtype=float)
    return [arr[:, i] for i in range(ncol)]


def solid_energy(frame_path: Path, dx: float, t_lo: float, t_hi: float) -> tuple[float, float, float]:
    """Return (t, volume-average solid temperature, stored energy [J]) for an axisymmetric frame."""
    with np.load(frame_path) as z:
        t = float(z["t"])
        raw = np.asarray(z["TS_S"], dtype=float)
        names = [k[len("specie_"):-len("_S")] for k in z.files
                 if k.startswith("specie_") and k.endswith("_S")]
        if not names:
            raise SystemExit("NO TEETH: frame has no specie_*_S fields")
        cap = np.zeros_like(raw)
        for name in names:
            cp = CP_OF.get(name)
            if cp is None:
                continue
            cap += np.asarray(z["specie_" + name + "_S"], dtype=float) * cp
    ts = t_lo + (t_hi - t_lo) * raw
    radial = (np.arange(ts.shape[0], dtype=float) + 0.5) * dx
    dvol = 2.0 * np.pi * radial[:, None] * dx * dx
    weight = float(np.sum(cap * dvol))
    if weight <= 0:
        raise SystemExit("NO TEETH: zero solid capacity in %s" % frame_path)
    energy = float(np.sum(cap * (ts - SOURCE_T) * dvol))
    return t, SOURCE_T + energy / weight, energy, weight


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", required=True, help="leg directory holding step_*.npz and the CSVs")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--t-lo", type=float, default=250.0, help="solid Trange lower bound [K]")
    ap.add_argument("--t-hi", type=float, default=2300.0, help="solid Trange upper bound [K]")
    ap.add_argument("--c-tot", type=float, default=9.73, help="total solid heat capacity [J/K]")
    ap.add_argument("--exp",
                    default="data/reference/park_macro_tga/879K/experiment/temperature_park.csv")
    args = ap.parse_args(argv)

    leg = Path(args.leg)
    frames = sorted(leg.glob("step_*.npz")) + sorted((leg / "ckpt").glob("step_*.npz"))
    if len(frames) < 3:
        print("NO TEETH: %d frame(s) under %s" % (len(frames), leg))
        return 2
    surf_p = leg / "TS_surface_point.csv"
    cent_p = leg / "TS_center_point.csv"
    for p in (surf_p, cent_p):
        if not p.exists():
            print("NO TEETH: missing %s" % p)
            return 2
    t_s, v_s = read_cols(surf_p, 2)
    t_c, v_c = read_cols(cent_p, 2)
    if t_s.size < 20 or t_c.size < 20:
        print("NO TEETH: too few probe samples (%d / %d)" % (t_s.size, t_c.size))
        return 2

    hist = [solid_energy(f, args.dx, args.t_lo, args.t_hi) for f in frames]
    times = np.array([h[0] for h in hist])
    tav = np.array([h[1] for h in hist])
    ener = np.array([h[2] for h in hist])
    cap_t = np.array([h[3] for h in hist])

    ts_at = np.interp(times, t_s, v_s)
    tc_at = np.interp(times, t_c, v_c)
    design = np.vstack([ts_at - tc_at, np.ones_like(times)]).T
    coef, *_ = np.linalg.lstsq(design, tav - tc_at, rcond=None)
    pred = tc_at + design @ coef
    ss_res = float(np.sum((tav - pred) ** 2))
    ss_tot = float(np.sum((tav - np.mean(tav)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    print("leg %s  frames %d  fit Tavg = Tc + w*(Ts - Tc) + b, w = %.4f b = %.3f K  R2 = %.5f"
          % (leg, len(frames), coef[0], coef[1], r2))
    if r2 < 0.90:
        print("NOTE: two-probe fit is weak (R2 %.4f); implied energies are order-of-magnitude only" % r2)

    te, vs, ve = read_cols(Path(args.exp), 3)
    print("")
    print("  C_tot(t) is the solid heat capacity actually present in the frame, so it falls as wood")
    print("  converts; the anchored columns subtract each side's own t=0 value.")
    print("")
    print("   t [s]   C_tot [J/K]   Tavg_ours   Tavg_exp   dT_anch [K]   dT_anch/dt [K/s]")
    anchor = None
    prev = None
    for t, ta, e, ct in zip(times, tav, ener, cap_t):
        se = float(np.interp(t, te, vs))
        ce = float(np.interp(t, te, ve))
        tae = ce + coef[0] * (se - ce) + coef[1]
        if anchor is None:
            anchor = (ta, tae)
        d = (ta - anchor[0]) - (tae - anchor[1])
        rate = "      -" if prev is None else "%+7.3f" % ((d - prev[1]) / (t - prev[0]))
        print("  %6.1f   %11.3f   %9.3f  %9.3f   %+9.3f   %s"
              % (t, ct, ta, tae, d, rate.rjust(7)))
        prev = (t, d)
        if t == times[0]:
            continue
    print("")
    print("CAVEAT: Tavg_exp applies OUR radial shape weight to the measured two probes; it is usable")
    print("only while the two temperature profiles are similar, which is exactly what is in question.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
