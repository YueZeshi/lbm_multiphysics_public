"""Compare how the two formats book solid thermal mass near the particle surface (OI-16).

Role:
    Reads one checkpoint of a 3D leg and one of an axial leg and prints, over the cells that
    hold solid, the geometric bookkeeping the two face-flux operators inherit: the solid-mass
    equivalent volume ``sum(phi*V)``, the cell volume that carries it ``sum(V)``, and the ratio
    of the two -- which is exactly how much more thermal mass the operator books than the solid
    actually has, because both adapters use ``cap = cp*rhos`` per CELL while the solid in a cut
    cell only fills ``phi`` of it.  Audit 5.69.6 (OI-16) needs that factor on both sides before
    any claim about "ax heats a thin shell, 3D spreads the heat" can be attributed.
Callers:
    ``python scripts/experiments/solid_heat_partition.py --leg3d runs/_fv879 --legax runs/_axleak_fv150``;
    ``docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md`` names the readings.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0


def _frames(directory):
    out = []
    for path in sorted(glob.glob(os.path.join(directory, "step_*.npz"))):
        with np.load(path) as z:
            t = float(np.asarray(z["t"]).reshape(-1)[0]) if "t" in z else float("nan")
        out.append((t, path))
    return out


def _ring_volumes(nr, nz, dr, dz):
    r_c = (np.arange(nr) + 0.5) * dr
    return (2.0 * np.pi * r_c * dr * dz)[:, None] * np.ones((1, nz))


def _stats(directory, want_t, tol, dx, fmt):
    frames = _frames(directory)
    if not frames:
        raise SystemExit("NO TEETH: no step_*.npz under " + directory)
    t, path = min(frames, key=lambda f: abs(f[0] - want_t))
    if abs(t - want_t) > tol:
        raise SystemExit("NO TEETH: nearest frame is %.4f s, wanted %.1f" % (t, want_t))
    with np.load(path) as z:
        solid = np.asarray(z["solid"], dtype=np.float64)
        ts = np.asarray(z["TS_S"], dtype=np.float64)
    temp = V_REF + V_SCALE * ts
    if fmt == "3d":
        vol = np.full(solid.shape, dx ** 3)
    else:
        vol = _ring_volumes(solid.shape[0], solid.shape[1], dx, dx)
    live = solid > 0.0
    m_eq = float((solid * vol)[live].sum())
    v_all = float(vol[live].sum())
    t_live = temp[live]
    w = (solid * vol)[live]
    stats = {
        "t": t,
        "file": os.path.basename(path),
        "cells": int(live.sum()),
        "V_eq": m_eq,
        "V_cells": v_all,
        "mass_per_cell_volume": v_all / m_eq if m_eq else float("nan"),
        "T_mean": float((t_live * w).sum() / w.sum()) if w.sum() else float("nan"),
        "T_max": float(t_live.max()) if t_live.size else float("nan"),
    }
    for cut in (0.3, 0.5, 0.9):
        stats["mass_share_phi_lt_%.1f" % cut] = float(w[solid[live] < cut].sum() / w.sum())
    for thr in (473.0, 600.0, 700.0):
        stats["mass_share_T_gt_%d" % int(thr)] = float(w[t_live > thr].sum() / w.sum())
    return stats


def _print(tag, s):
    print("PARTITION %s: t=%.4f s frame=%s cells=%d" % (tag, s["t"], s["file"], s["cells"]))
    print("   V_eq=phi*V=%.6e m3  V_cells=%.6e m3  V_cells/V_eq=%.4f (operator thermal mass / solid mass)"
          % (s["V_eq"], s["V_cells"], s["mass_per_cell_volume"]))
    print("   T_mass_weighted=%.3f K  T_max=%.3f K" % (s["T_mean"], s["T_max"]))
    print("   solid mass share phi<0.3/0.5/0.9 = %.3f / %.3f / %.3f"
          % (s["mass_share_phi_lt_0.3"], s["mass_share_phi_lt_0.5"], s["mass_share_phi_lt_0.9"]))
    print("   solid mass share T>473/600/700 K = %.3f / %.3f / %.3f"
          % (s["mass_share_T_gt_473"], s["mass_share_T_gt_600"], s["mass_share_T_gt_700"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg3d", required=True, help="directory with 3D step_*.npz")
    ap.add_argument("--legax", required=True, help="directory with axial step_*.npz")
    ap.add_argument("--dx", type=float, default=1.0e-3, help="cell size [m] (both directions)")
    ap.add_argument("--time", type=float, action="append", help="report time(s) [s], default 150")
    ap.add_argument("--tol", type=float, default=3.0, help="frame tolerance [s]")
    args = ap.parse_args(argv)
    times = args.time or [150.0]
    for want in times:
        s3 = _stats(args.leg3d, want, args.tol, args.dx, "3d")
        sa = _stats(args.legax, want, args.tol, args.dx, "ax")
        _print("3d", s3)
        _print("ax", sa)
        print("   RATIO (3d/ax): V_cells/V_eq %.3f  T_mean %.3f  T_max %.3f"
              % (s3["mass_per_cell_volume"] / sa["mass_per_cell_volume"],
                 s3["T_mean"] / sa["T_mean"], s3["T_max"] / sa["T_max"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
