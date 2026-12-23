#!/usr/bin/env python
"""Role: axisymmetric GAS and SOLID energy books at one instant from a checkpoint frame.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.226;
docs/design/acceptance_rescoping_2026-11-23.md section 8.76.18 (P-G2, P-S1).

Why it exists: h*SAV = 2e5 W/(m^3 K) and the gas volumetric capacity is ~5.7e2 J/(m^3 K),
so a 4 K gas-solid gap already means ~8e5 W/m^3 of exchange. Any argument about "why is
the gas cold" or "where did the missing 36 K go" has to start from the terms below.

Three tables per frame:
  (G) gas transport reconstruction -- q_cond / q_adv from finite differences on the frame.
      At dx = 1 mm these are first order on a field that moves ~100 K/mm, so only domain
      integrals are trustworthy; cell values are printed to show the cancellation.
  (S) solid book -- q_add = cp_s*rhos*dS*scale/dt is exactly what the kernels stamped into
      TS_dS (radiation + exchange + reaction heat). Subtracting the reconstructed radiation
      and exchange leaves the reaction heat, with no finite differences involved.
  (G-S) the same book for the gas, so exchange closes on both sides.

Conventions (do not guess these):
  * ax frame shape (NR, NZ); r_j = (j + 0.5) * dx; stored scalars are 250 + 2050 * S
    (src/LBM/LBM_ax/_core.py TF_v_ref / TF_v_scale)
  * frame rho is the LATTICE density; the physical gas density is p0 / (R_specific * T)
    (src/LBM/LBM_ax/_step_sources.py _rho_phys), p0 = 1e5 Pa
  * frame v[..., 0] is radial, v[..., 1] axial, v[..., 2] identically zero on runs/_r9ax
  * gas properties are those of N2 (the park6 inlet is N2 = 1.0): Sutherland mu, NASA7 cp,
    corrected Eucken k = mu*Cv*(1.32 + 1.77*R/Cv)
  * exchange is q = h*SAV*(TF - TS) [W/m^3] on solid>0 and rhos>tol cells
    (src/LBM/LBM_ax/_step_sources.py:1600), with the implicit factor (1-exp(-a))/a of
    analytic_exchange_heat (src/LBM/common/_thermal_base.py:119) applied here as well
  * radiation is eps*sigma*(S/V)*(Tamb^4 - T^4nonlocal) with S/V = field/dx, signed so that
    a POSITIVE value means the phase GAINS heat (the kernels use quartic_exchange(T, Tamb))
  * kernel capacities: fluid_capacity = cp*rho_phys*max(1-solid,0) (case sets
    capacityDensity: physical and fluidCapacityVolumetric: true); solid = cp_s*rhos
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

SIGMA = 5.670374419e-08
T0 = 250.0
TC = 2050.0
P0 = 1.0e5
R_N2 = 296.8
MU_AS = 1.67212e-06
MU_TS = 170.672
EUCK_C1 = 1.32
EUCK_C2 = 1.77

# NASA7 N2 (Gordon-McBride): low band 300-1000 K, high band 1000-5000 K.
N2_LOW = (3.298677, 1.4082404e-03, -3.963222e-06, 5.641515e-09, -2.444854e-12)
N2_HIGH = (2.92664, 1.4879768e-03, -5.68476e-07, 1.0097038e-10, -6.753351e-15)

# park6 solid phases: wood 1800, intermediate/char 1054 (thermalPropertiesSolid).
CP_SOLID = {"wood": 1800.0, "intermediate": 1054.0, "char": 1054.0, "moisture": 4180.0}


def cp_n2(T):
    """N2 mass-specific heat capacity [J/(kg K)] from the two NASA7 bands."""
    T = np.asarray(T, dtype=np.float64)
    lo, hi = N2_LOW, N2_HIGH
    cpl = R_N2 * (lo[0] + T * (lo[1] + T * (lo[2] + T * (lo[3] + T * lo[4]))))
    cph = R_N2 * (hi[0] + T * (hi[1] + T * (hi[2] + T * (hi[3] + T * hi[4]))))
    return np.where(T < 1000.0, cpl, cph)


def mu_sutherland(T):
    """Dynamic viscosity [Pa s], OpenFOAM sutherlandTransport form."""
    return MU_AS * T ** 1.5 / (T + MU_TS)


def k_eucken(T):
    """Corrected-Eucken gas conductivity [W/(m K)]."""
    cp = cp_n2(T)
    cv = np.maximum(cp - R_N2, 1.0)
    return mu_sutherland(T) * cv * (EUCK_C1 + EUCK_C2 * R_N2 / cv)


def exchange_factor(dt, h_sav, c_f, c_s):
    """(1 - exp(-a))/a of analytic_exchange_heat, a = dt*h_sav*(1/c_f + 1/c_s)."""
    a = dt * h_sav * (1.0 / np.maximum(c_f, 1e-12) + 1.0 / np.maximum(c_s, 1e-12))
    small = a < 1e-3
    safe = np.where(small, 1.0, a)
    return np.where(small, 1.0 - 0.5 * a, (1.0 - np.exp(-safe)) / safe)


def _get(f, key):
    if key not in f.files:
        raise SystemExit(f"frame has no {key!r}")
    return np.asarray(f[key], dtype=np.float64)


def grad_r(a, dx):
    """Centred difference in r; the axis uses the symmetry condition dT/dr = 0."""
    g = np.empty_like(a)
    g[1:-1, :] = (a[2:, :] - a[:-2, :]) / (2.0 * dx)
    g[0, :] = 0.0
    g[-1, :] = (a[-1, :] - a[-2, :]) / dx
    return g


def grad_z(a, dx):
    """Centred difference in z with one-sided ends (axis 1 is axial)."""
    g = np.empty_like(a)
    g[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / (2.0 * dx)
    g[:, 0] = (a[:, 1] - a[:, 0]) / dx
    g[:, -1] = (a[:, -1] - a[:, -2]) / dx
    return g


def div_r_flux(r, flux_r, dx):
    """(1/r) d(r F_r)/dr on the cell-centred radial grid, F_r given at faces."""
    rF = r[:, None] * flux_r
    nr = flux_r.shape[0]
    d = np.zeros_like(flux_r)
    d[1:nr - 1, :] = (rF[1:nr - 1, :] - rF[0:nr - 2, :]) / dx
    d[nr - 1, :] = -rF[nr - 2, :] / dx
    return d / r[:, None]


def budget(path, dx, Tamb, eps, dt=1.25e-3):
    with np.load(path, allow_pickle=False) as f:
        t = float(f["t"])
        tf = T0 + TC * _get(f, "TF_S")
        ts = T0 + TC * _get(f, "TS_S")
        solid = _get(f, "solid")
        coef = _get(f, "TS_exchangeCoef")
        surf = _get(f, "TS_exchangeSurface")
        v = _get(f, "v")
        dS_f = _get(f, "TF_dS")
        dS_s = _get(f, "TS_dS")
        rhos = _get(f, "rhos")
        emis = _get(f, "TS_emissivity")
        s_rad = _get(f, "TS_radiation_surface") / dx
        # specie_<name>_S are DENSITIES [kg/m^3] (their sum equals rhos, and
        # rhos/solid == 1050 on runs/_r9ax), not mass fractions: weighting them by cp
        # gives the volumetric solid capacity directly.
        dens_s = np.zeros_like(solid)
        for name, value in CP_SOLID.items():
            key = f"specie_{name}_S"
            if key in f.files:
                dens_s = dens_s + value * _get(f, key)
        sv = (_get(f, "TS_fluid_radiation_surface") / dx
              if "TS_fluid_radiation_surface" in f.files else None)
    nr = tf.shape[0]
    r = (np.arange(nr) + 0.5) * dx
    vol1d = 2.0 * np.pi * r * dx * dx

    rho_phys = P0 / (R_N2 * tf)
    cp = cp_n2(tf)
    k = k_eucken(tf)
    eps_s = np.maximum(1.0 - solid, 0.0)
    dens = rho_phys * cp * eps_s
    dens_s = dens_s * (np.maximum(rhos, 0.0) > 1e-12)

    h_sav = np.where((solid > 0.0) & (rhos > 1e-12), coef * surf, 0.0)
    fac = exchange_factor(dt, h_sav, dens, dens_s)
    q_ex = fac * h_sav * (tf - ts)

    vr = v[..., 0]
    vz = v[..., 1]
    q_adv = dens * (vr * grad_r(tf, dx) + vz * grad_z(tf, dx))
    q_cond = div_r_flux(r, k * grad_r(tf, dx), dx) + grad_z(k * grad_z(tf, dx), dx)

    q_rad_s = emis * SIGMA * s_rad * (Tamb ** 4 - ts ** 4)
    q_rad_g = np.zeros_like(tf)
    if sv is not None:
        q_rad_g = eps * SIGMA * sv * (Tamb ** 4 - tf ** 4)

    q_add_g = dens * dS_f * TC / dt
    q_add_s = dens_s * dS_s * TC / dt
    return {
        "t": t, "r": r, "dx": dx, "vol": vol1d, "tf": tf, "ts": ts, "solid": solid,
        "cp": cp, "k": k, "rho": rho_phys, "dens": dens, "dens_s": dens_s,
        "q_ex": q_ex, "q_adv": q_adv, "q_cond": q_cond,
        "q_rad_s": q_rad_s, "q_rad_g": q_rad_g,
        "q_add_g": q_add_g, "q_add_s": q_add_s,
        "q_rxn_s": q_add_s - q_rad_s - q_ex,  # UNUSABLE while TS_dS is zero in frames
        "q_rxn_g": q_add_g - q_rad_g + q_ex,
        "q_bal_g": q_add_g - (q_adv + q_cond),
        "E_gas": float((dens * tf * vol1d[:, None]).sum()),
        "E_solid": float((dens_s * ts * vol1d[:, None]).sum()),
        "vr": vr, "vz": vz,
    }


def _band_rows(res, bands_mm, lo, hi, keys):
    """Volume-weighted band means [W/m^3] and the matching volume integrals [W]."""
    r = res["r"]
    rows, tot = [], {key: 0.0 for key in keys}
    for b0, b1 in bands_mm:
        sel = (r * 1e3 >= b0) & (r * 1e3 < b1)
        if not sel.any():
            continue
        w = np.repeat(res["vol"][sel][:, None], hi - lo, axis=1)
        mean, integ = [], []
        for key in keys:
            q = res[key][sel, lo:hi]
            integ.append(float((q * w).sum()))
            mean.append(integ[-1] / w.sum())
        for i, key in enumerate(keys):
            tot[key] += integ[i]
        tfm = float((res["tf"][sel, lo:hi] * w).sum() / w.sum())
        tsm = float((res["ts"][sel, lo:hi] * w).sum() / w.sum())
        so = float((res["solid"][sel, lo:hi] * w).sum() / w.sum())
        rows.append((b0, b1, mean, tfm, tsm, so))
    return rows, tot


def _table(title, keys, rows, tot, head):
    print(title)
    print(head)
    for b0, b1, mean, tfm, tsm, so in rows:
        print(f"   {b0:4.1f}-{b1:4.1f} mm |" + "".join(f" {x:9.3e}" for x in mean)
              + f"  | {tfm:6.1f} {tsm:6.1f} {so:5.3f}")
    print("   integral [W] |" + "".join(f" {tot[k]:9.3e}" for k in keys))


def report(res, bands_mm, zc_mm, slab, path, whole=False):
    dx = res["dx"]
    if whole:
        lo, hi, where = 0, res["tf"].shape[1], "whole z domain"
    else:
        zc = round(zc_mm * 1e-3 / dx)
        lo = max(0, zc - slab)
        hi = min(res["tf"].shape[1], zc + slab + 1)
        where = f"z slab [{lo}, {hi})"
    print(f"== {path}  t = {res['t']:.3f} s   {where}   dx = {dx:g} m"
          f"   E_gas = {res['E_gas']:.4e} J   E_solid = {res['E_solid']:.4e} J")

    tail = "  |  TF    TS  solid"
    k1 = ("q_ex", "q_adv", "q_cond")
    r1, t1 = _band_rows(res, bands_mm, lo, hi, k1)
    _table("   (G) gas transport reconstruction [W/m^3]  (q_ex > 0: gas LOSES to solid)",
           k1, r1, t1, "   band (r)      |      q_ex      q_adv     q_cond" + tail)

    k2 = ("q_rad_s", "q_ex")
    r2, t2 = _band_rows(res, bands_mm, lo, hi, k2)
    _table("   (S) solid sources [W/m^3]  (q_add unreadable: TS_dS is identically zero in"
          " checkpoints);  q_rad > 0: solid GAINS from the wall;  q_ex > 0: solid GAINS from gas",
           k2, r2, t2, "   band (r)      |     q_rad       q_ex" + tail)

    k3 = ("q_add_g", "q_rad_g", "q_ex", "q_rxn_g", "q_bal_g")
    r3, t3 = _band_rows(res, bands_mm, lo, hi, k3)
    _table("   (G-S) gas book [W/m^3]  q_rxn = q_add - q_rad + q_ex;  q_bal = q_add - adv - cond",
           k3, r3, t3, "   band (r)      |     q_add      q_rad       q_ex     q_rxn     q_bal" + tail)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("frame", nargs="+")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--dt", type=float, default=1.25e-3)
    ap.add_argument("--tamb", type=float, default=879.0)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--z-centre", type=float, default=150.0, help="[mm]")
    ap.add_argument("--slab", type=int, default=2)
    ap.add_argument("--whole", action="store_true", help="integrate over the whole z domain")
    ap.add_argument("--bands", type=float, nargs="+",
                    default=[0.5, 3.0, 6.0, 9.0, 12.0, 13.0, 14.0, 20.0, 27.0],
                    help="band edges in mm")
    args = ap.parse_args(argv)
    bands = list(zip(args.bands[:-1], args.bands[1:]))
    rc = 0
    for path in args.frame:
        res = budget(path, args.dx, args.tamb, args.eps, args.dt)
        report(res, bands, args.z_centre, args.slab, path, whole=args.whole)
        if not np.isfinite(res["q_add_s"]).all() or float((res["dens_s"]).max()) <= 0.0:
            print("   NO TEETH: non-finite solid source or zero solid capacity")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())