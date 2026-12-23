"""Role: Price the solid-phase re-emission term (eps*sigma*S/V*T^4) at one checkpoint frame,
        in total and per depth band, against the absorbed wall radiation it subtracts from.

Callers: audit docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.156 and the EX-3
    pre-registration in docs/design/acceptance_rescoping_2026-11-23.md 8.37.4.  Reads the same
    frames as scripts/experiments/{solid_power_parts,early_shape_scaling,cr_judge}.py.

Why: ``common/_thermal_base.py::solid_radiation`` returns

    q_vol[i] = eps * sigma * (rad_surface[i] / dx) * (Tamb^4 - T^4)     [W/m^3]

so the net wall input is an absorption MINUS an emission that grows as T^4.  The reference 3D
case sets ``radiationProperties.E 0.0`` (CHANGELOG 5.142, OI-43), i.e. it keeps the absorption
and drops the emission entirely.  Before running any arm we can price the difference from a
single frame:

    A[i]      = rad_surface[i] * dx^2                  [m^2]   radiating area of the cell
    P_abs     = sum_i eps_i * sigma * A[i] * Tamb^4     [W]
    P_emit    = sum_i eps_i * sigma * A[i] * T[i]^4     [W]
    P_net     = P_abs - P_emit  (this is the P_rad column of solid_power_parts.py)

``P_emit`` is therefore exactly the power a case with E = 0 would keep.  It is small while the
particle is cold and grows with T; the depth table shows whether it is a skin term or a bulk one.

Usage:

    python scripts/experiments/reemission_power.py runs/_oi42g1/ckpt/step_0060000.npz
    python scripts/experiments/reemission_power.py FRAME.npz --band 0,5e-4,1e-3,1.5e-3,2e-3,3e-3
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
SIGMA = 5.670374419e-8
TAMB = 783.0
DEFAULT_BINS = (0.0, 5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 6e-3, 9e-3, 12.5e-3)


def no_teeth(msg: str) -> None:
    print(f"NO TEETH: {msg}")
    raise SystemExit(2)


def field(z, name: str) -> np.ndarray:
    if name not in z.files:
        no_teeth(f"frame has no {name!r}; keys are {sorted(z.files)[:12]} ...")
    return np.asarray(z[name], dtype=np.float64)


def physical(v: np.ndarray) -> np.ndarray:
    return V_REF + V_SCALE * v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("frame")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--tamb", type=float, default=TAMB)
    ap.add_argument("--centre", default="0.0265,0.0265,0.150")
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--band", default="")
    args = ap.parse_args(argv)

    cx, cy, cz = (float(v) for v in args.centre.split(","))
    dx = args.dx
    with np.load(args.frame) as z:
        solid = field(z, "solid")
        surface = field(z, "TS_radiation_surface")
        emis = field(z, "TS_emissivity")
        ts = physical(field(z, "TS_S"))

    # z is the last axis: (nx, ny, nz)
    nx, ny, nz = solid.shape
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    zz = (np.arange(nz) + 0.5) * dx
    gx, gy, gz = np.meshgrid(x, y, zz, indexing="ij")
    r = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2)
    depth = args.radius - r

    n_rad = int(np.count_nonzero(surface > 0.0))
    if n_rad == 0:
        no_teeth("no cell carries a radiating area (radiation off in this leg?)")
    if not np.any(solid > 0.0):
        no_teeth("no solid cell")

    live = solid > 0.0
    area = surface * dx ** 2
    coef = emis * SIGMA * area
    p_abs = float(np.sum(coef[live]) * args.tamb ** 4)
    p_emit = float(np.sum(coef[live] * ts[live] ** 4))
    a_tot = float(np.sum(area[live]))
    print(f"frame      {args.frame}")
    print(f"radiating cells {n_rad}, live solid cells {int(np.count_nonzero(live))}, "
          f"A_total {a_tot:.6e} m^2, mean eps {np.mean(emis[live]):.4f}")
    print(f"Tamb       {args.tamb:.3f} K   (the absorption is sigma*A*Tamb^4 by construction)")
    print(f"P_abs      {p_abs:+.4f} W")
    print(f"P_emit     {-p_emit:+.4f} W")
    print(f"P_net      {p_abs - p_emit:+.4f} W   (solid_power_parts P_rad)")
    if p_abs > 0:
        print(f"emission caps the net at {100.0 * p_emit / p_abs:.1f} % of the absorption")

    bins = [float(v) for v in args.band.split(",")] if args.band else list(DEFAULT_BINS)
    print("")
    print("band [mm]        cells   A [m^2]      T_mean   P_abs [W]  P_emit [W]   net [W]")
    edges = [(-1.0e9, bins[0])] + list(zip(bins[:-1], bins[1:]))
    edges.append((bins[-1], 1.0e9))
    for lo, hi in edges:
        m = live & (depth >= lo) & (depth < hi)
        n = int(np.count_nonzero(m))
        if n == 0:
            continue
        a = float(np.sum(area[m]))
        pa = float(np.sum(coef[m]) * args.tamb ** 4)
        pe = float(np.sum(coef[m] * ts[m] ** 4))
        tag = f"{lo * 1e3:6.3f}..{hi * 1e3:6.3f}" if lo > -1.0e8 else "   <0 (outside)"
        if hi > 1.0e8:
            tag = f"{bins[-1] * 1e3:6.3f}..   inf"
        print(f"{tag}  {n:7d}  {a:.4e}  {np.mean(ts[m]):8.2f}  {pa:+9.4f}  {-pe:+9.4f}  {pa - pe:+9.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
