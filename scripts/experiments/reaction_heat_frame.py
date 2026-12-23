"""Solid-phase reaction heat from a single ax/3D checkpoint frame.

Role: rebuild the instantaneous Arrhenius rates from the frame (solid species densities +
solid temperature), multiply by -deltaH, and report the reaction heat per radial band in watts.
Fills the one channel that the checkpoints cannot provide directly (``TS_dS`` is identically
zero in saved frames -- OI-59), without touching the kernels.

Callers: offline diagnosis only; evidence for docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md
section 5.228.

Rate law mirrors src/LBM/LBM_ax/_chemical.py: consumed = S_first*(1 - exp(-k*dt)) with
k = A*T**b*exp(-Ea/(R*T)) and S_first the first reactant solid density [kg/m^3], so the
instantaneous volumetric rate is k * S_first [kg/(m^3 s)]. Heat release uses R26:
Q = -deltaH * rate (deltaH < 0 is exothermic).

Teeth: with ``--check-prev`` the wood consumption integral is compared against the measured
frame-to-frame wood inventory change; a factor-of-two mismatch returns 1 so a wrong rate law
cannot be reported as physics.

ASCII-only output (GBK consoles).
"""

import argparse
import sys
from itertools import pairwise

import numpy as np

T0, TSCALE = 250.0, 2050.0
RU = 8.31446261815324
BANDS = [0.0, 4.0, 8.0, 10.0, 11.0, 12.0, 12.7, 13.5, 15.0, 20.0, 27.0]

# name, first reactant, product, A, b, Ea [J/mol], deltaH [J/kg]
REACTIONS = [
    ("R1_wood_to_tar", "wood", "tar", 1.08e10, 0.0, 1.48e5, 8.0e4),
    ("R2_wood_to_syngas", "wood", "syngas", 4.38e9, 0.0, 1.527e5, 8.0e4),
    ("R3_wood_to_intermediate", "wood", "intermediate", 3.75e6, 0.0, 1.117e5, 8.0e4),
    ("R4_intermediate_to_char", "intermediate", "char", 1.38e10, 0.0, 1.61e5, -3.0e5),
    ("R5_tar_to_char", "tar", "char", 1.0e5, 0.0, 1.08e5, -4.2e4),
    ("R6_tar_to_syngas", "tar", "syngas", 4.28e6, 0.0, 1.08e5, -4.2e4),
]


def load(path):
    f = np.load(path)
    ts = T0 + TSCALE * np.asarray(f["TS_S"], dtype=np.float64)
    t_val = float(f["t"]) if "t" in f else float("nan")
    return f, ts, t_val


def density(f, name):
    key = "specie_" + name + "_S"
    if key in f:
        return np.asarray(f[key], dtype=np.float64)
    return np.zeros_like(np.asarray(f["TS_S"], dtype=np.float64))


def rates(f, ts):
    out = []
    for name, first, _prod, a, b, ea, dh in REACTIONS:
        s_first = density(f, first)
        k = a * np.power(ts, b) * np.exp(-ea / (RU * np.maximum(ts, 1.0)))
        r = k * s_first
        out.append((name, r, dh, int((r > 0).sum())))
    return out


DRYING = ("D0_drying", "moisture", "H2O", 13.6, 0.0, 2.41e4, 2.26e6)


def drying(f, ts):
    """Return the D0 drying entry (endothermic: deltaH = +2.26 MJ/kg)."""
    _name, first, _prod, a, b, ea, dh = DRYING
    s = density(f, first)
    k = a * np.power(ts, b) * np.exp(-ea / (RU * np.maximum(ts, 1.0)))
    r = k * s
    return [(DRYING[0], r, dh, int((r > 0).sum()))]


def main(argv):
    ap = argparse.ArgumentParser(description="Solid reaction heat from a checkpoint frame")
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--with-drying", action="store_true",
                    help="also book the D0 drying sink (moisture => H2O, endothermic)")
    ap.add_argument("--check-prev", action="store_true",
                    help="compare wood consumption with the previous frame inventory change")
    args = ap.parse_args(argv)
    rc = 0
    prev = None
    for path in args.frames:
        f, ts, t_val = load(path)
        nr, nz = ts.shape
        r_mid = (np.arange(nr) + 0.5) * args.dx
        vol = 2.0 * np.pi * r_mid[:, None] * args.dx * args.dx * np.ones((1, nz))
        rs = rates(f, ts)
        if args.with_drying:
            rs = rs + drying(f, ts)
        print(f"{path}  t = {t_val:.3f} s  shape {ts.shape}")
        print(" reaction                     rate [kg/s]     Q [W]   live cells")
        q_tot = 0.0
        wood_cons = 0.0
        for name, r, dh, nlive in rs:
            rate_int = float((r * vol).sum())
            q = float((-dh * r * vol).sum())
            q_tot += q
            if name.startswith(("R1", "R2", "R3")):
                wood_cons += rate_int
            print(f" {name:<26s} {rate_int:12.4e}  {q:9.4f}  {nlive:9d}")
        print(f" TOTAL reaction heat {q_tot:+.4f} W")
        print(" band [mm]        Q_rxn [W]")
        for lo, hi in pairwise(BANDS):
            sel = (r_mid * 1.0e3 >= lo) & (r_mid * 1.0e3 < hi)
            if not sel.any():
                continue
            q_band = float(sum((-dh * r * vol)[sel].sum() for _n, r, dh, _l in rs))
            print(f"{lo:6.2f}-{hi:<6.2f}  {q_band:+14.4f}")
        m_wood = float((density(f, "wood") * vol).sum())
        print(f" wood inventory {m_wood:.6e} kg  (consumption rate {wood_cons:.4e} kg/s)")
        if args.check_prev and prev is not None:
            (_f_prev, _ts_prev, t_prev), m_prev = prev
            dt = t_val - t_prev
            if dt > 0 and m_prev > 0:
                measured = (m_prev - m_wood) / dt
                ratio = measured / wood_cons if wood_cons > 0 else float("inf")
                print(f" check: measured {(m_prev - m_wood):.4e} kg over {dt:.1f} s -> {measured:.4e} kg/s"
                      f"  vs integral {wood_cons:.4e} kg/s  (ratio {ratio:.3f})")
                if not (0.5 <= ratio <= 2.0):
                    print(" NO TEETH: rate integral disagrees with the inventory change by more than 2x")
                    rc = 1
        prev = ((f, ts, t_val), m_wood)
        print()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
