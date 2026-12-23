"""Role: energy history of the solid bed along a parked pyrolysis leg - sensible
enthalpy on a FIXED bed capacity, its frame-to-frame rate, the two external power
channels, the surviving matrix mass, and the "gap ladder": what lifting the whole
profile by the measured surface gap to a reference series would cost.

Callers: audit 5.220 (879 K matched pair); anyone asking "is the deficit a power
scale or a profile shape".

Two things this tool is careful about, both learned the hard way:

* The capacity is cp * rhos * V with rhos = solid * 1050 kg/m^3 (the BED capacity,
  audit 5.145); the older C_SOLID * solid * V form understates every energy by
  1/solid = 1.667 on park6.
* E is taken on the INITIAL capacity, not the frame capacity.  Porosity evolution
  converts matrix into gas, so the frame capacity falls (9.73 -> 3.31 J/K on the
  879 K 3D leg) and an E built on it collapses even while the bed heats - the
  departing material takes its enthalpy with it.  Use --frame-cap for that (mass-
  weighted) view, which is printed as T_mean only.

TS_dS is ZERO in every parked frame (checked on both formats, five frames), so the
reaction power cannot be recovered after the fact from checkpoints; this tool
therefore does not attempt a closure and says so.

Usage::

    python scripts/experiments/solid_energy_history.py --tamb 879 --leg 3d1=runs/_t879dx10d125:3d:1.0e-3 --leg ax1=runs/_r9axdt250:ax:1.0e-3
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
SIGMA = 5.670374419e-8
CP_SOLID = 1800.0
RHO_MATRIX = 1050.0
T_ZERO = 305.0

REF_879_SURF = {5.0: 384.6013, 20.0: 538.3872, 50.0: 707.4395, 60.0: 795.7090,
                90.0: 849.4200, 100.0: 869.3760, 120.0: 890.1910, 150.0: 887.5574}


def no_teeth(msg):
    print("NO TEETH: " + msg)
    raise SystemExit(2)


def volumes(fmt, shape, dx):
    if fmt == "3d":
        return np.full(shape, dx ** 3)
    if fmt != "ax":
        no_teeth("unknown format " + repr(fmt) + "; use 3d or ax")
    nr, nz = shape
    r = (np.arange(nr, dtype=float) + 0.5) * dx
    return (2.0 * np.pi * r * dx * dx)[:, None] * np.ones((nr, nz))


def _frames(d):
    out = glob.glob(os.path.join(d, "ckpt", "*.npz"))
    if not out:
        out = glob.glob(os.path.join(d, "step_*.npz"))
    return out


def load(path, fmt, dx, tamb):
    d = np.load(path, allow_pickle=False)
    need = ("solid", "rhos", "TS_S", "TS_radiation_surface", "TS_emissivity",
            "TS_exchangeCoef", "TS_exchangeSurface")
    missing = [k for k in need if k not in d.files]
    if missing:
        no_teeth(path + " misses " + str(missing))
    sol = np.asarray(d["solid"], dtype=float)
    rho = np.asarray(d["rhos"], dtype=float)
    ts = V_REF + V_SCALE * np.asarray(d["TS_S"], dtype=float)
    rad = np.asarray(d["TS_radiation_surface"], dtype=float)
    emis = np.asarray(d["TS_emissivity"], dtype=float)
    coef = np.asarray(d["TS_exchangeCoef"], dtype=float)
    surf = np.asarray(d["TS_exchangeSurface"], dtype=float)
    gas_key = next((k for k in ("TS_F", "TF_S") if k in d.files), None)
    tf = V_REF + V_SCALE * np.asarray(d[gas_key], dtype=float) if gas_key else None
    vol = volumes(fmt, sol.shape, dx)
    mask = sol > 1e-9
    q_rad = emis * SIGMA * (rad / dx) * (tamb ** 4 - ts ** 4)
    out = {
        "t": float(d["t"]),
        "ts": ts,
        "mask": mask,
        "vol": vol,
        "rho": rho,
        "cap_frame": float((CP_SOLID * rho * vol)[mask].sum()),
        "m_s": float((rho * vol)[mask].sum()),
        "T_surf": float((ts * mask).max()),
        "P_rad": float((q_rad * vol)[mask].sum()),
        "P_exch": (float((coef * surf * (tf - ts) * vol)[mask].sum())
                   if tf is not None else float("nan")),
    }
    out["T_mean_frame"] = (float((CP_SOLID * rho * vol * ts)[mask].sum() / out["cap_frame"])
                          if out["cap_frame"] else float("nan"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True,
                    metavar="LABEL=DIR:FMT:DX")
    ap.add_argument("--tamb", type=float, required=True,
                    help="wall / ambient temperature in K for the radiation channel; must be given, the 783 K default of the 783 K campaign is wrong for 879 K legs")
    args = ap.parse_args(argv)

    legs = {}
    for spec in args.leg:
        label, rest = spec.split("=", 1)
        d, fmt, dxs = rest.rsplit(":", 2)
        legs[label] = (d, fmt, float(dxs))

    for label, (d, fmt, dx) in legs.items():
        frames = sorted(_frames(d), key=lambda p: os.path.basename(p))
        if not frames:
            no_teeth(label + ": no checkpoints under " + d)
        rows = sorted((load(p, fmt, dx, args.tamb) for p in frames), key=lambda r: r["t"])
        if len(rows) < 2:
            no_teeth(label + ": need at least two frames")
        rho0 = rows[0]["rho"]
        cap0 = CP_SOLID * rho0 * rows[0]["vol"]
        m0 = rows[0]["mask"]
        c_fix = float(cap0[m0].sum())
        print("")
        print("== " + label + "  (" + d + ", " + fmt + ", dx = " + format(dx, ".3g")
              + " m, tamb = " + format(args.tamb, ".0f") + " K, " + str(len(rows)) + " frames)")
        print("   C_fix = " + format(c_fix, ".4f") + " J/K (initial capacity), m0 = "
              + format(rows[0]["m_s"], ".5e") + " kg")
        print("  {:>7}  {:>8}  {:>9}  {:>10}  {:>9}  {:>8}  {:>8}  {:>9}  {:>10}".format(
            "t[s]", "T_surf", "T_mean", "E_fix[J]", "C_frame", "P_rad", "P_exch", "m_s[kg]", "dE/dt"))
        prev = None
        for r in rows:
            e_fix = float((cap0 * (r["ts"] - T_ZERO))[m0].sum())
            r["E_fix"] = e_fix
            if prev is None or r["t"] <= prev["t"]:
                rate = "n/a"
            else:
                rate = format((e_fix - prev["E_fix"]) / (r["t"] - prev["t"]), "+.3f")
            print("  {:>7.2f}  {:>8.2f}  {:>9.2f}  {:>10.1f}  {:>9.4f}  {:>8.3f}  {:>8.3f}  {:>9.3e}  {:>10}"
                  .format(r["t"], r["T_surf"], r["T_mean_frame"], e_fix,
                          r["cap_frame"], r["P_rad"], r["P_exch"], r["m_s"], rate))
            prev = r

        print("  gap ladder vs of3d 879 K surface (C_fix * dT: first-order cost of")
        print("  lifting the whole fixed bed volume by the surface gap)")
        print("    {:>7}  {:>8}  {:>9}  {:>10}  {:>11}".format(
            "t[s]", "T_surf", "dT_gap", "dQ_gap[J]", "dP_gap[W]"))
        for r in rows:
            ref = None
            for t_ref, v in REF_879_SURF.items():
                if abs(r["t"] - t_ref) <= 1.0:
                    ref = v
                    break
            if ref is None:
                continue
            dt_gap = ref - r["T_surf"]
            print("    {:>7.2f}  {:>8.2f}  {:>+9.2f}  {:>+10.1f}  {:>+11.3f}".format(
                r["t"], r["T_surf"], dt_gap, c_fix * dt_gap,
                c_fix * dt_gap / r["t"] if r["t"] > 0 else float("nan")))
        ts_arr = np.array([r["t"] for r in rows])
        q_rad = float(np.trapezoid([r["P_rad"] for r in rows], ts_arr))
        e_last = rows[-1]["E_fix"]
        q_exch = float(np.trapezoid([r["P_exch"] for r in rows], ts_arr))
        residual = e_last - (q_rad + q_exch)
        print("  int P_rad  dt over the frames = " + format(q_rad, ".1f") + " J")
        print("  int P_exch dt over the frames = " + format(q_exch, ".1f") + " J")
        print("  E_fix(last) = " + format(e_last, ".1f") + " J   E_fix/intP_rad = "
              + format(e_last / q_rad if q_rad else float("nan"), ".4f"))
        print("  residual E_fix - int(P_rad+P_exch) = " + format(residual, ".1f")
              + " J  (reaction heat and bookkeeping; frames store TS_dS = 0, so it is not decomposeable after the fact)")
        print("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
