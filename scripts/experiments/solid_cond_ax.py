"""Solid-side conduction divergence by radial band (axisymmetric checkpoints).

Role: read ax frames and report, per radial band, the net power the solid gains from
conduction and from wall radiation, so the surface energy balance can be closed on the
solid side without touching the kernels.

Callers: manual analysis; evidence for docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md
section 5.227.

Conservation self-check (teeth): with an insulated solid boundary the whole-domain
conduction integral must vanish; the script returns 1 when |sum| exceeds
1e-6 * sum|flux|, so a sign or face-index mistake cannot be read as physics.

ASCII-only output (GBK consoles).
"""

import argparse
import sys
from itertools import pairwise

import numpy as np

SIGMA = 5.670374419e-8
T0, TSCALE = 250.0, 2050.0
DEFAULT_K = {"wood": 0.2046, "intermediate": 0.0936, "char": 0.0936}
BANDS = [0.0, 4.0, 8.0, 10.0, 11.0, 12.0, 12.7, 13.5, 15.0, 20.0, 27.0]


def _harm(a, b):
    return 2.0 * a * b / np.maximum(a + b, 1.0e-12)


def read_frame(path, dx, tamb, eps):
    f = np.load(path)
    keys = list(f.keys())
    ts = T0 + TSCALE * np.asarray(f["TS_S"], dtype=np.float64)
    dens = np.zeros_like(ts)
    kk = np.zeros_like(ts)
    for k in keys:
        if not (k.startswith("specie_") and k.endswith("_S")):
            continue
        name = k[len("specie_"):-len("_S")]
        if name not in DEFAULT_K:
            continue
        y = np.asarray(f[k], dtype=np.float64)
        dens += y
        kk += y * DEFAULT_K[name]
    ok = dens > 1.0e-9
    if not ok.any():
        raise SystemExit("NO TEETH: no solid species densities in " + path)
    kk = np.where(ok, kk / np.maximum(dens, 1.0e-12), 0.0)
    nr, nz = ts.shape
    r = (np.arange(nr) + 0.5) * dx
    kf = np.zeros((nr + 1, nz))
    kf[1:nr] = _harm(kk[:-1], kk[1:])
    dtdr = np.zeros((nr + 1, nz))
    dtdr[1:nr] = (ts[1:] - ts[:-1]) / dx
    p_r = -kf * dtdr * (2.0 * np.pi * np.arange(nr + 1)[:, None] * dx * dx)
    kz = np.zeros((nr, nz + 1))
    kz[:, 1:nz] = _harm(kk[:, :-1], kk[:, 1:])
    dtdz = np.zeros((nr, nz + 1))
    dtdz[:, 1:nz] = (ts[:, 1:] - ts[:, :-1]) / dx
    p_z = -kz * dtdz * (2.0 * np.pi * r[:, None] * dx * dx)
    net_out = (p_r[1:] - p_r[:-1]) + (p_z[:, 1:] - p_z[:, :-1])
    net_out = np.where(ok, net_out, 0.0)
    p_rad = np.zeros_like(ts)
    if "TS_radiation_surface" in keys:
        sv = np.asarray(f["TS_radiation_surface"], dtype=np.float64) / dx
        p_rad = eps * SIGMA * sv * (tamb ** 4 - ts ** 4) * (2.0 * np.pi * r[:, None] * dx * dx)
    t_val = float(f["t"]) if "t" in keys else float("nan")
    scale = float(np.abs(p_r).sum() + np.abs(p_z).sum())
    return r, ts, dens, net_out, p_rad, t_val, scale


def report(path, dx, tamb, eps):
    r, ts, dens, net_out, p_rad, t_val, scale = read_frame(path, dx, tamb, eps)
    resid = float(net_out.sum())
    if abs(resid) > 1.0e-6 * max(scale, 1.0e-30):
        print(f"NO TEETH: conduction integral does not vanish: {resid:.3e} W (flux scale {scale:.3e} W)")
        return 1
    print(f"{path}  t = {t_val:.3f} s  shape {ts.shape}  dens_max {dens.max():.1f} kg/m^3")
    print(" band [mm]      P_cond_in [W]    P_rad_in [W]   Ts_mean [K]")
    tot_c = tot_r = 0.0
    for a, b in pairwise(BANDS):
        sel = (r * 1.0e3 >= a) & (r * 1.0e3 < b)
        if not sel.any():
            continue
        pc = float(-net_out[sel].sum())
        pr = float(p_rad[sel].sum())
        solid_here = sel[:, None] & (dens > 1.0e-9)
        tm = float(ts[solid_here].mean()) if solid_here.any() else float("nan")
        tot_c += pc
        tot_r += pr
        print(f"{a:6.2f}-{b:<6.2f}  {pc:14.4f}  {pr:14.4f}  {tm:12.2f}")
    print(f"TOTAL         {tot_c:14.4f}  {tot_r:14.4f}")
    print(f"self-check: |sum(net_out)| = {abs(resid):.3e} W over flux scale {scale:.3e} W -> OK")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description="Solid conduction vs radiation by radial band")
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--tamb", type=float, default=879.0)
    ap.add_argument("--eps", type=float, default=1.0)
    args = ap.parse_args(argv)
    rc = 0
    for p in args.frames:
        rc |= report(p, args.dx, args.tamb, args.eps)
        print()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
