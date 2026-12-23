"""Role: reprice the gas-solid exchange with the kernel's own analytic cap.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (sec 5.190).

gas_solid_radial_profile.py integrates coef*surf*(Tf-Ts) -- the UNCAPPED per-second
rate.  The kernel does not use that number: analytic_exchange_heat
(src/LBM/common/_thermal_base.py:119-134) multiplies by
ratio = (1-exp(-a))/a with a = dt*hA*(1/c_f + 1/c_s) so that a stiff cell cannot
overshoot.  When a is of order one the two differ by a large factor, so any energy
budget that mixes the uncapped tool with a real power is wrong.  This script prints
a, the cap, both powers, and the ratio of the corrected total to the uncapped total,
per radial band.

Read-only; no solver call.  NO TEETH if the capacities are missing or zeros.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

NO_TEETH = 2
R_GAS = 287.0
P_ATM = 100000.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", required=True, help="DIR holding ckpt/step_*.npz")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--centre", required=True)
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--cp-gas", type=float, default=1050.0)
    ap.add_argument("--cp-solid", type=float, default=None,
                    help="solid cp J/kg/K (default: read TS_cp if present, else 1054)")
    ap.add_argument("--t-offset", type=float, default=250.0)
    ap.add_argument("--t-scale", type=float, default=2050.0)
    ap.add_argument("--edges-mm", default="0,2,4,6.25,8,10,11,11.7,12.2,12.7")
    args = ap.parse_args(argv)

    path = Path(args.leg) / "ckpt" / ("step_%07d.npz" % args.step)
    if not path.exists():
        raise SystemExit("NO TEETH: no frame %s" % path)
    z = np.load(path)
    for key in ("TF_S", "TS_S", "solid", "rho", "rhos", "TS_exchangeCoef",
                "TS_exchangeSurface"):
        if key not in z:
            raise SystemExit("NO TEETH: %s has no %r" % (path.name, key))

    Tf = args.t_offset + np.asarray(z["TF_S"], float) * args.t_scale
    Ts = args.t_offset + np.asarray(z["TS_S"], float) * args.t_scale
    solid = np.asarray(z["solid"], float)
    rho_lat = np.asarray(z["rho"], float)
    rhos = np.asarray(z["rhos"], float)
    coef = np.asarray(z["TS_exchangeCoef"], float)
    surf = np.asarray(z["TS_exchangeSurface"], float)

    k = (P_ATM / (R_GAS * Tf)) * (args.dx / args.dt) ** 2 / 3.0
    p_abs = P_ATM + k * (rho_lat - 1.0)
    rho_g = p_abs / (R_GAS * Tf)

    cp_s = args.cp_solid
    if cp_s is None:
        cp_s = 1054.0
    c_f = rho_g * args.cp_gas
    c_s = cp_s * np.maximum(rhos, 1e-30)

    cx, cy, cz = (float(x) for x in args.centre.split(","))
    nx, ny, nz = Tf.shape
    idx = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz),
                               indexing="ij"), axis=-1).astype(np.float64)
    pos = (idx + 0.5) * args.dx
    r = np.sqrt((pos[..., 0] - cx) ** 2 + (pos[..., 1] - cy) ** 2
                + (pos[..., 2] - cz) ** 2)

    kern = (solid > 0) & (solid < 1) & (rhos > 1e-29)
    if kern.sum() < 100:
        raise SystemExit("NO TEETH: only %d exchange cells" % int(kern.sum()))
    dV = args.dx ** 3
    hA = coef * surf
    dT = Tf - Ts
    a = args.dt * hA * (1.0 / np.maximum(c_f, 1e-30) + 1.0 / np.maximum(c_s, 1e-30))
    a_safe = np.maximum(a, 1e-12)
    ratio = (1.0 - np.exp(-a_safe)) / a_safe

    p_unc = float(np.sum((hA * dT)[kern]) * dV)
    p_cap = float(np.sum((hA * dT * ratio)[kern]) * dV)
    print("== %s  exchange cells %d" % (path.name, int(kern.sum())))
    print("   hA = coef*surf : median %.4e W/(m^3 K)" % np.median(hA[kern]))
    print("   c_f median %.4e J/(m^3 K)   c_s median %.4e J/(m^3 K)"
          % (np.median(c_f[kern]), np.median(c_s[kern])))
    print("   a = dt*hA*(1/cf+1/cs): median %.4f  p90 %.4f  max %.3f"
          % (np.median(a[kern]), np.percentile(a[kern], 90), a[kern].max()))
    print("   cap ratio (1-exp(-a))/a: median %.4f" % np.median(ratio[kern]))
    print("   P_exch UNCAPPED = %+9.4f W     CAPPED = %+9.4f W     ratio %s"
          % (p_unc, p_cap, ("%.4f" % (p_cap / p_unc)) if p_unc else "nan"))

    edges = np.array([float(x) for x in args.edges_mm.split(",")]) * 1e-3
    print("   bands (capped / uncapped):")
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = kern & (r >= lo) & (r < hi)
        if not band.any():
            continue
        pu = float(np.sum((hA * dT)[band]) * dV)
        pc = float(np.sum((hA * dT * ratio)[band]) * dV)
        print("     %5.2f-%5.2f mm n=%5d capped %+8.4f W   uncapped %+8.4f W   "
              "dT mean %+7.2f K"
              % (lo * 1e3, hi * 1e3, int(band.sum()), pc, pu, dT[band].mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
