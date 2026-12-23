"""Role: price the gas that percolates the particle -- interior transport and its enthalpy.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (sec 5.189/5.190),
docs/design/acceptance_rescoping_2026-11-23.md (sec 8.68).

Sec 5.187 showed the solver never sources gas continuity, so pyrolysis gas cannot
drive an Stefan flow out of the particle.  Sec 5.189 then measured that the gas
INSIDE the particle is nevertheless advected at about half the free-stream speed,
so "no source" must not be read as "stagnant".  This script prices that transport.

Two numbers per frame, both on a closed spherical surface at r = radius:

  * net mass flux      mdot = closed_integral( rho_g u.n dA )
  * gross enthalpy     P     = closed_integral( rho_g cp T u.n dA )

and the interior/free-stream speed ratio that says whether the particle is
transparent to the imposed through-flow.

Density convention (verified against src/LBM/LBM3D/_pressure.py:5-9): the lattice
density is an AFFINE image of absolute pressure, p_abs = P0 + k(T)*(rho_lat - 1)
with k = rho_ref(T) u_ref^2/3, so the REAL gas density is rho_g = p_abs/(R T).
Using rho_lat * rho_ref(305 K) instead over-counts by T/305 and turns a 10 W
surface flux into 28 W -- the mistake this file exists to avoid.

Read-only post-processing of a checkpoint frame; no solver call.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

NO_TEETH = 2
R_GAS = 287.0
P_ATM = 100000.0


def load_frame(run_dir, step=None):
    d = Path(run_dir) / "ckpt"
    frames = sorted(d.glob("step_*.npz"))
    if not frames:
        raise SystemExit(f"NO TEETH: no checkpoint frames under {d}")
    path = frames[-1] if step is None else d / f"step_{step:07d}.npz"
    if not path.exists():
        raise SystemExit(f"NO TEETH: no frame {path.name} under {d}")
    z = np.load(path)
    for key in ("v", "rho", "TF_S", "solid", "tLattice"):
        if key not in z:
            raise SystemExit(f"NO TEETH: {path.name} has no {key!r} array")
    return path, z


def frame_fields(z, dx, dt, t_offset, t_scale):
    """Physical gas fields: velocity [m/s], kelvin, real gas density [kg/m^3]."""
    v = np.asarray(z["v"], dtype=np.float64) * (dx / dt)
    rho_lat = np.asarray(z["rho"], dtype=np.float64)
    T = t_offset + np.asarray(z["TF_S"], dtype=np.float64) * t_scale
    solid = np.asarray(z["solid"], dtype=np.float64)
    k = (P_ATM / (R_GAS * T)) * (dx / dt) ** 2 / 3.0
    p_abs = P_ATM + k * (rho_lat - 1.0)
    rho_g = p_abs / (R_GAS * T)
    return v, T, rho_g, solid


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True, help="LABEL=DIR (repeatable)")
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--centre", required=True, help="x,y,z (comma separated, metres)")
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--cp", type=float, default=1050.0, help="gas cp, J/kg/K")
    ap.add_argument("--shell-mm", type=float, default=0.6, help="surface shell half-width, mm")
    ap.add_argument("--steps", default="", help="comma separated step numbers (default: all)")
    ap.add_argument("--t-offset", type=float, default=250.0, help="normalize.Trange lower bound, K")
    ap.add_argument("--t-scale", type=float, default=2050.0, help="normalize.Trange width, K")
    ap.add_argument("--t-inlet", type=float, default=None,
                    help="inlet gas temperature; enables the mdot*cp*(T_in - T_shell) line")
    args = ap.parse_args(argv)

    cx, cy, cz = (float(x) for x in args.centre.split(","))
    dx, dt, cp, R = args.dx, args.dt, args.cp, args.radius
    if args.steps:
        steps = [int(s) for s in args.steps.split(",") if s.strip()]
    else:
        steps = [None]

    for spec in args.leg:
        if "=" not in spec:
            raise SystemExit(f"bad --leg {spec!r}, use LABEL=DIR")
        label, run_dir = spec.split("=", 1)
        for step in steps:
            path, z = load_frame(run_dir, step)
            v, T, rho_g, solid = frame_fields(z, dx, dt, args.t_offset, args.t_scale)
            t_lat = float(np.asarray(z["tLattice"]).ravel()[0])
            if not (np.isfinite(v).all() and np.isfinite(T).all()):
                raise SystemExit(f"NO TEETH: non-finite fields in {path.name}")
            nx, ny, nz = T.shape
            idx = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz),
                                       indexing="ij"), axis=-1).astype(np.float64)
            pos = (idx + 0.5) * dx
            d = pos - np.array([cx, cy, cz])
            r = np.sqrt((d ** 2).sum(-1))
            ur = np.sum(v * d, axis=-1) / np.maximum(r, 1e-12)

            interior = (solid > 1e-6) & (r < R)
            free = (solid < 1e-6) & (r > R) & (r < 2 * R)
            if interior.sum() < 100 or free.sum() < 100:
                raise SystemExit(f"NO TEETH: {int(interior.sum())} interior / "
                                 f"{int(free.sum())} free cells in {path.name}")
            shell = np.abs(r - R) < args.shell_mm * 1e-3
            if shell.sum() < 50:
                raise SystemExit(f"NO TEETH: only {int(shell.sum())} shell cells in {path.name}")

            umag = np.linalg.norm(v, axis=-1)
            dA = 4.0 * np.pi * R ** 2 / shell.sum()
            mdot = float(np.sum(rho_g[shell] * ur[shell]) * dA)
            p_gross = float(np.sum(rho_g[shell] * ur[shell] * T[shell]) * dA * cp)

            print(f"== {label}  ({path.name}, tLattice={t_lat:.0f})")
            print(f"   interior n={int(interior.sum())}  mean|u|={umag[interior].mean():.4e} m/s"
                  f"   free n={int(free.sum())}  mean|u|={umag[free].mean():.4e} m/s"
                  f"   ratio={umag[interior].mean()/max(umag[free].mean(), 1e-30):.4f}")
            print(f"   shell r={R*1e3:.1f}+-{args.shell_mm:.1f} mm: T={T[shell].mean():.1f} K  "
                  f"rho_g={rho_g[shell].mean():.4f} kg/m^3  mean u_r={ur[shell].mean():+.4e} m/s")
            print(f"   net mass flux  mdot = {mdot:+.4e} kg/s   mdot*cp = {mdot*cp:+.4e} W/K")
            print(f"   gross enthalpy rho cp T u.n dA = {p_gross:+8.3f} W   "
                  f"(peak-to-peak over the shell {np.ptp(T[shell]):.1f} K)")
            if args.t_inlet is not None:
                print(f"   through-flow delivered heat mdot*cp*({args.t_inlet:.0f}-T_shell)"
                      f" = {mdot*cp*(args.t_inlet - T[shell].mean()):+8.3f} W")
            if interior.sum():
                r_res = R / max(abs(ur[interior].mean()), 1e-30)
                print(f"   residence R/|u_r| inside = {r_res:.3f} s   "
                      f"(interior dT/dt scale {cp*mdot:.3e} W/K)")
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
