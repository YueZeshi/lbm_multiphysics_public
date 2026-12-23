"""Role: price the intra-particle gas outflow against the reference surface dip at 119-128 s.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (sec 5.187), design 8.65.

The reference (porousGasificationFoam) adds pyrolysis gas to the gas *continuity*
equation, so gas generated inside the particle percolates outward.  Our solver
adds species mass (specie.S += dS) but never adds it to rho, so there is no
Stefan/Darcy outflow.  This script answers one question: is the gas production
rate large enough that an outward flux of internal gas could cool the rim by
the observed dip amplitude?

Inputs are the reference CSVs only - no solver state.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

NO_TEETH = 2

DEFAULT_YIELDS = "data/reference/park_macro_tga/783K/of3d/mass_yields.csv"
DEFAULT_PROBES = "data/reference/park_macro_tga/783K/of3d/temperature_probes_1s.csv"


def _cols(path):
    with open(path, encoding="utf-8") as fh:
        header = None
        rows = []
        for line in fh:
            if line.startswith("#"):
                if header is None and "time_s" in line:
                    header = [c.strip() for c in line.lstrip("#").split(",")]
                continue
            if not line.strip():
                continue
            rows.append([float(x) for x in line.split(",")])
    if header is None:
        raise SystemExit(f"NO TEETH: no header with time_s in {path}")
    return header, np.array(rows, dtype=float)


def load_yields(path):
    header, arr = _cols(path)
    idx = {name: i for i, name in enumerate(header)}
    for need in ("time_s", "m_gas_plus_tar_m0", "m_wood_m0", "m_char_m0"):
        if need not in idx:
            raise SystemExit(f"NO TEETH: {path} has no column {need}")
    return arr[:, idx["time_s"]], arr[:, idx["m_gas_plus_tar_m0"]], arr[:, idx["m_wood_m0"]]


def load_probes(path):
    header, arr = _cols(path)
    idx = {name: i for i, name in enumerate(header)}
    keys = ["Ts_solid_surface_K", "Ts_solid_mid_K", "Ts_solid_center_K"]
    for k in keys:
        if k not in idx:
            raise SystemExit(f"NO TEETH: {path} has no column {k}")
    return arr[:, idx["time_s"]], {k: arr[:, idx[k]] for k in keys}


def rate_curve(t, m_norm, m0, smooth=3):
    """dm/dt in kg/s from a cumulative normalised mass curve."""
    m = m_norm * m0
    dt = np.gradient(t)
    r = np.gradient(m) / dt
    if smooth > 1:
        k = np.ones(smooth) / smooth
        r = np.convolve(r, k, mode="same")
    return r


def interp(t, y, tq):
    return float(np.interp(tq, t, y))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yields", default=DEFAULT_YIELDS)
    ap.add_argument("--probes", default=DEFAULT_PROBES)
    ap.add_argument("--m0", type=float, default=5.426059616e-03)
    ap.add_argument("--cp-gas", type=float, default=1800.0, help="J/kg/K, gas specific heat")
    ap.add_argument("--shell-c", type=float, default=2.2, help="J/K, rim shell heat capacity")
    ap.add_argument("--dip", type=float, default=10.11, help="K, observed dip amplitude")
    ap.add_argument("--dip-window", default="119,128")
    ap.add_argument("--times", default="100,110,119,128,140,150")
    ap.add_argument("--tol-m0", type=float, default=0.01)
    args = ap.parse_args(argv)

    if not Path(args.yields).exists():
        raise SystemExit(f"NO TEETH: missing {args.yields}")
    t, gas, wood = load_yields(args.yields)
    tp, probes = load_probes(args.probes)
    if len(t) < 20:
        raise SystemExit(f"NO TEETH: only {len(t)} yield rows")

    # teeth: cumulative gas+tar must end near 0.8 m0 and wood must vanish
    if abs(gas[-1] - 0.8) > 0.05:
        raise SystemExit(f"NO TEETH: gas+tar end {gas[-1]:.4f} m0 is not ~0.8")
    if wood[-1] > args.tol_m0:
        raise SystemExit(f"NO TEETH: wood end {wood[-1]:.4f} m0 is not ~0")

    r_gas = rate_curve(t, gas, args.m0)
    r_wood = -rate_curve(t, wood, args.m0)
    i_pk = int(np.argmax(r_gas))
    lo, hi = (float(x) for x in args.dip_window.split(","))
    t_dip = 0.5 * (lo + hi)
    dt = np.gradient(t)
    dm_dip = float(np.sum(r_gas[(t >= lo) & (t <= hi)] * dt[(t >= lo) & (t <= hi)]))

    print(f"# yields  : {args.yields}  ({len(t)} rows, {t[0]:.0f}-{t[-1]:.0f} s)")
    print(f"# probes  : {args.probes}")
    print(f"# m0      : {args.m0:.6e} kg   cp_gas {args.cp_gas:.0f} J/kg/K   shell C {args.shell_c:.3f} J/K")
    print(f"# gas+tar peaks at t = {t[i_pk]:.1f} s with {r_gas[i_pk]*1e6:.1f} mg/s "
          f"({r_gas[i_pk]/args.m0*100:.3f} %/s of m0)")
    print(f"# wood loss peaks at t = {t[int(np.argmax(r_wood))]:.1f} s with "
          f"{r_wood[int(np.argmax(r_wood))]*1e6:.1f} mg/s")
    print(f"# gas+tar produced in {lo:.0f}-{hi:.0f} s: {dm_dip*1e6:.2f} mg "
          f"({dm_dip/args.m0*100:.2f} % m0)")
    print()

    need = args.shell_c * args.dip / (hi - lo)
    print(f"# power needed to move the rim by {args.dip:.2f} K in {hi-lo:.0f} s "
          f"with shell C = {args.shell_c:.2f} J/K : {need:.2f} W")
    print()

    hdr = ("   t[s]  dm_gas[mg/s]  Ts_surf[K]  Ts_mid[K]  gap[K]  "
           "P_env[W]  P_env/cp_frac")
    print(hdr)
    for tq in (float(x) for x in args.times.split(",")):
        rq = interp(t, r_gas, tq)
        ts = interp(tp, probes["Ts_solid_surface_K"], tq)
        tm = interp(tp, probes["Ts_solid_mid_K"], tq)
        gap = ts - tm
        p_env = rq * args.cp_gas * gap
        print(f"{tq:7.1f}  {rq*1e6:11.2f}  {ts:10.2f}  {tm:9.2f}  {gap:6.2f}  "
              f"{p_env:7.2f}  {p_env/need:13.2f}")

    i_dip = int(np.argmin(np.abs(t - t_dip)))
    r_dip = float(r_gas[i_dip])
    ts_dip = interp(tp, probes["Ts_solid_surface_K"], t_dip)
    tm_dip = interp(tp, probes["Ts_solid_mid_K"], t_dip)
    p_dip = r_dip * args.cp_gas * (ts_dip - tm_dip)
    print()
    print(f"# at the dip centre ({t_dip:.1f} s): gas rate {r_dip*1e6:.2f} mg/s, "
          f"surface-mid {ts_dip-tm_dip:.2f} K -> envelope {p_dip:.2f} W = {p_dip/need:.2f} x needed")
    verdict = "SUFFICIENT" if p_dip >= need else "INSUFFICIENT"
    print(f"# GAS-OUTFLOW {verdict}: envelope {p_dip:.2f} W vs needed {need:.2f} W")
    if p_dip < need:
        print("# reading: even a fully advected internal gas stream cannot move the rim by the")
        print("#          observed dip at this production rate - look elsewhere (rim-local sink).")
    else:
        print("# reading: an advected internal gas stream has enough enthalpy flux to cool the rim;")
        print("#          the reference has it (porousGasificationFoam sources gas continuity),")
        print("#          our solver does not (specie.S += dS leaves rho untouched).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
