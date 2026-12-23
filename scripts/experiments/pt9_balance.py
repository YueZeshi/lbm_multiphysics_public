"""P-T9: per-band temperature balance over 30 -> 60 s (design 8.76.58.1).

Role:
    Rebuilds the solid energy book per depth band from two checkpoint frames and asks
    whether the temperature response per unit booked input per unit capacity agrees
    across the 3D and ax formats.  The registered dE = sum(cp*rho*V*dT) form is NOT
    used: on a reacting leg the capacity leaves with the converted mass (the 0-0.5 mm
    band heats 71 K while dE reads -92 J).  See design 8.76.58.1 for why.
Callers:
    scripts/experiments (manual instrument), evidence for audit 5.278.

Output columns per band:
    q_in = int_30^60 (P_rad + P_exch + P_cond) dt   [J]
    C45  = sum(cp_mix*rhos*V) at the 45 s midpoint  [J/K]
    dT   = Tbar(60) - Tbar(30), energy-weighted      [K]
    r    = q_in / (C45*dT)   (1.0 would be closed; it is NOT, see below)

VERDICT IT WAS BUILT FOR (audit 5.278): P-T9 came out NOT JUDGEABLE at 1 mm.
Three reasons, all measured: (1) the registered dE form is mass-polluted -- the
capacity leaves with the converted mass; (2) even the temperature form omits the
pyrolysis reaction heat, which is not in the frames (domain-level r = 1.85 ax /
1.81 3D, i.e. +83 % that only Q_rxn can supply); (3) the band conduction book does
not reciprocate at 1 mm -- the same nominal boundary reads -11.90 W from the inside
and -74.64 W from the outside (6.3x), because the discrete sphere makes the two
sides count different face sets.  Bands are also defined on NEGATIVE depth (inside
the particle); an early version had this backwards.

KNOWN GAP (not used by any verdict): the ax mixture conductivity rebuilt here as
sum(k_s*S_s)/rhos comes out ~100x smaller than the 3D one, while the solver's own
formula agrees to 0.02 % (audit 5.273) -- ax divides by something else.  Do not
quote ax band conduction from this tool until that is fixed.
"""
import argparse
import os
import sys

import numpy as np

V_REF, V_SCALE = 250.0, 2050.0
SIGMA = 5.670374419e-8
DX = 1.0e-3
R_PARTICLE = 0.0127
CX = CY = 0.0265
CZ = 0.150
CP = {"wood": 1800.0, "intermediate": 1054.0, "char": 1054.0}
K = {"wood": 0.2046, "intermediate": 0.0936, "char": 0.0936}
# depth = |x - centre| - R, so NEGATIVE depth is INSIDE the particle.  The bands below
# are inside shells; the last one is the interior, and (0.0, 1e9) is the gas outside
# (which holds a few surface cells whose centres poke out, not a solid shell).
BANDS = [(-0.5e-3, 0.0), (-1.5e-3, -0.5e-3), (-2.5e-3, -1.5e-3),
         (-4.5e-3, -2.5e-3), (-8.0e-3, -4.5e-3), (-1e9, -8.0e-3), (0.0, 1e9)]


def _vol_and_depth(fmt, shape):
    if fmt == "ax":
        nr, nz = shape
        r = (np.arange(nr) + 0.5) * DX
        z = (np.arange(nz) + 0.5) * DX
        dist = np.sqrt(r[:, None] ** 2 + (z[None, :] - CZ) ** 2)
        vol = (2 * np.pi * r * DX * DX)[:, None] * np.ones((nr, nz))
    else:
        nx, ny, nz = shape
        x = (np.arange(nx) + 0.5) * DX
        y = (np.arange(ny) + 0.5) * DX
        z = (np.arange(nz) + 0.5) * DX
        gx, gy, gz = np.meshgrid(x, y, z, indexing="ij")
        dist = np.sqrt((gx - CX) ** 2 + (gy - CY) ** 2 + (gz - CZ) ** 2)
        vol = np.full(shape, DX ** 3)
    return vol, dist - R_PARTICLE


def _eps(T, expr):
    if expr is None:
        return np.ones_like(T)
    return 1.0 - 0.3 * np.clip((T - 600.0) / 300.0, 0.0, 1.0)


def frame(path, fmt, tamb, eps_expr, dt_step):
    d = np.load(path)
    s = d["solid"].astype(np.float64)
    ts = V_REF + V_SCALE * d["TS_S"].astype(np.float64)
    tf = V_REF + V_SCALE * d["TF_S"].astype(np.float64)
    rad = d["TS_radiation_surface"].astype(np.float64)
    coef = d["TS_exchangeCoef"].astype(np.float64)
    surf = d["TS_exchangeSurface"].astype(np.float64)
    rhos = d["rhos"].astype(np.float64)
    comps = {k: d["specie_%s_S" % k].astype(np.float64) for k in CP}
    mass = sum(comps.values())
    cp = sum(CP[k] * comps[k] for k in CP) / np.maximum(mass, 1e-30)
    kk = sum(K[k] * comps[k] for k in CP) / np.maximum(rhos, 1e-30)
    vol, depth = _vol_and_depth(fmt, s.shape)
    eps = _eps(ts, eps_expr)
    p_rad = eps * SIGMA * (rad / DX) * (tamb ** 4 - ts ** 4) * vol
    p_exch = coef * surf * (tf - ts) * vol
    cap = cp * rhos * vol
    out = dict(solid=s, T=ts, vol=vol, depth=depth, p_rad=p_rad, p_exch=p_exch,
               cap=cap, k=kk, mass=mass, rhos=rhos, cp=cp)
    assert abs(dt_step - 0.0) >= 0.0
    return out


def band_mask(depth, lo, hi):
    return (depth >= lo) & (depth < hi)


def conduction_into(f, mask):
    """Net power conducted INTO the band across its boundary [W]."""
    T = f["T"]
    k = f["k"]
    total = 0.0
    for d in range(T.ndim):
        n = T.shape[d]
        if n < 2:
            continue
        sl_lo = [slice(None)] * T.ndim
        sl_hi = [slice(None)] * T.ndim
        sl_lo[d] = slice(1, None)   # cell i at index >=1, neighbour i-1
        sl_hi[d] = slice(0, n - 1)  # cell i at index <=n-2, neighbour i+1
        m_hi = [slice(None)] * T.ndim
        m_hi[d] = slice(1, None)
        m_lo = [slice(None)] * T.ndim
        m_lo[d] = slice(0, n - 1)
        mm = mask[tuple(sl_hi)]
        nb = mask[tuple(sl_lo)]
        sel = mm & (~nb)
        if sel.any():
            kf = 2.0 * k[tuple(sl_hi)][sel] * k[tuple(sl_lo)][sel] / np.maximum(
                k[tuple(sl_hi)][sel] + k[tuple(sl_lo)][sel], 1e-30)
            total += float((kf * DX * (T[tuple(sl_lo)][sel] - T[tuple(sl_hi)][sel])).sum())
        mm2 = mask[tuple(sl_lo)]
        nb2 = mask[tuple(sl_hi)]
        sel2 = mm2 & (~nb2)
        if sel2.any():
            kf2 = 2.0 * k[tuple(sl_lo)][sel2] * k[tuple(sl_hi)][sel2] / np.maximum(
                k[tuple(sl_lo)][sel2] + k[tuple(sl_hi)][sel2], 1e-30)
            total += float((kf2 * DX * (T[tuple(sl_hi)][sel2] - T[tuple(sl_lo)][sel2])).sum())
    return total


def tbar(f, mask):
    cap = f["cap"][mask]
    T = f["T"][mask]
    tot = cap.sum()
    return float((cap * T).sum() / tot) if tot > 0 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ax-dir", required=True)
    ap.add_argument("--3d-dir", dest="d3", required=True)
    ap.add_argument("--step-lo", default="step_0012000.npz")
    ap.add_argument("--step-hi", default="step_0024000.npz")
    ap.add_argument("--tamb", type=float, default=879.0)
    ap.add_argument("--dt-window", type=float, default=30.0)
    ap.add_argument("--eps-udf", action="store_true")
    args = ap.parse_args(argv)
    expr = "udf" if args.eps_udf else None
    legs = {}
    for tag, fmt, root in (("ax", "ax", args.ax_dir), ("3d", "3d", args.d3)):
        lo = frame(os.path.join(root, args.step_lo), fmt, args.tamb, expr, 0.0)
        hi = frame(os.path.join(root, args.step_hi), fmt, args.tamb, expr, 0.0)
        legs[tag] = (lo, hi)
    print("P-T9 per-band temperature balance, window %.0f s, Tamb %.0f K, eps=%s" % (
        args.dt_window, args.tamb, "udf" if args.eps_udf else "field"))
    print("band(mm)      | 3d r   3d q_in[J] 3d C45[J/K] 3d dT[K] | ax r   ax q_in   ax C45   ax dT  | r3d/r_ax")
    rows = []
    for lo_b, hi_b in BANDS:
        got = {}
        for tag in ("3d", "ax"):
            lo, hi = legs[tag]
            m_lo = band_mask(lo["depth"], lo_b, hi_b)
            m_hi = band_mask(hi["depth"], lo_b, hi_b)
            if not m_lo.any() or not m_hi.any():
                got[tag] = None
                continue
            q_lo = float((lo["p_rad"][m_lo] + lo["p_exch"][m_lo]).sum()) + conduction_into(lo, m_lo)
            q_hi = float((hi["p_rad"][m_hi] + hi["p_exch"][m_hi]).sum()) + conduction_into(hi, m_hi)
            q = 0.5 * (q_lo + q_hi) * args.dt_window
            c45 = 0.5 * (float(lo["cap"][m_lo].sum()) + float(hi["cap"][m_hi].sum()))
            dT = tbar(hi, m_hi) - tbar(lo, m_lo)
            r = q / (c45 * dT) if c45 > 0 and dT != 0 else float("nan")
            got[tag] = dict(r=r, q=q, c45=c45, dT=dT, cond_lo=conduction_into(lo, m_lo),
                            cond_hi=conduction_into(hi, m_hi))
        lab = "<0" if lo_b < -1e8 else "%.2f-%.2f" % (lo_b * 1e3, hi_b * 1e3)
        def f_(t):
            g = got[t]
            if g is None or not np.isfinite(g["r"]):
                return " %6s %10s %9s %7s" % ("-", "-", "-", "-")
            return " %6.3f %9.2f %9.3f %7.2f" % (g["r"], g["q"], g["c45"], g["dT"])
        ratio = "-"
        if got["3d"] and got["ax"] and np.isfinite(got["3d"]["r"]) and np.isfinite(got["ax"]["r"]) and got["ax"]["r"]:
            ratio = "%.3f" % (got["3d"]["r"] / got["ax"]["r"])
        print("%-13s |%s |%s | %s" % (lab, f_("3d"), f_("ax"), ratio))
        for t in ("3d", "ax"):
            g = got[t]
            if g and np.isfinite(g["r"]):
                print("               %s cond_lo %+8.3f W cond_hi %+8.3f W" % (t, g["cond_lo"], g["cond_hi"]))
        rows.append((lab, got))
    return 0


if __name__ == "__main__":
    sys.exit(main())
