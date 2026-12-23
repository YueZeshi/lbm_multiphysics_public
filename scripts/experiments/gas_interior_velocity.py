"""Role: measure whether the gas inside the particle actually moves (OI-49 carrier check).

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (sec 5.189), design 8.65.

Sec 5.187 showed the solver never sources gas continuity, so pyrolysis gas cannot
drive an outward flow.  That is only half the question: if the imposed through-flow
already percolates the particle (permeability is very high: darcy-high, coef 1e7),
then the interior gas is advected anyway and the "stagnant gas" reading would be
wrong.  This script reads the checkpoint velocity field directly and reports

  * mean/max |u| inside the particle (solid > 0, r < radius)
  * mean/max |u| in the free stream at the same height
  * the radial fraction of the interior velocity (is it moving outward/inward?)
  * the implied residence time R / |u_r|

Nothing here runs the solver: read-only post-processing of a checkpoint frame.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

NO_TEETH = 2


def load_frame(run_dir, step=None):
    d = Path(run_dir) / "ckpt"
    frames = sorted(d.glob("step_*.npz"))
    if not frames:
        raise SystemExit(f"NO TEETH: no checkpoint frames under {d}")
    path = frames[-1] if step is None else d / f"step_{step:07d}.npz"
    if not path.exists():
        raise SystemExit(f"NO TEETH: no frame {path.name} under {d}")
    z = np.load(path)
    for key in ("v", "solid"):
        if key not in z:
            raise SystemExit(f"NO TEETH: {path.name} has no '{key}' array")
    return path, z


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR (repeatable); DIR holds ckpt/step_*.npz")
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--centre", required=True, help="x,y,z (comma separated, metres)")
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--free-shell", type=float, default=2.0,
                    help="free-stream shell width in radii (particle to 2R here)")
    ap.add_argument("--velocity-unit", choices=["lu", "m/s"], default="lu")
    args = ap.parse_args(argv)

    cx, cy, cz = (float(x) for x in args.centre.split(","))
    dx = args.dx
    for spec in args.leg:
        if "=" not in spec:
            raise SystemExit(f"bad --leg {spec!r}, use LABEL=DIR")
        label, run_dir = spec.split("=", 1)
        path, z = load_frame(run_dir)
        v = np.asarray(z["v"], dtype=np.float64)
        solid = np.asarray(z["solid"], dtype=np.float64)
        if v.ndim != 4 or v.shape[-1] != 3:
            raise SystemExit(f"NO TEETH: unexpected v shape {v.shape}")
        nx, ny, nz = v.shape[:3]
        idx = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz),
                                   indexing="ij"), axis=-1).astype(np.float64)
        pos = (idx + 0.5) * dx
        r = np.sqrt((pos[..., 0] - cx) ** 2 + (pos[..., 1] - cy) ** 2
                    + (pos[..., 2] - cz) ** 2)
        inside = (solid > 1e-6) & (r < args.radius)
        free = (solid < 1.0) & (r > args.radius) & (r < args.radius * args.free_shell)
        if not inside.any():
            raise SystemExit(f"NO TEETH: no cells with solid>0 inside r<{args.radius} in {path.name}")
        umag = np.linalg.norm(v, axis=-1)
        radial = np.zeros_like(umag)
        dr = np.stack([pos[..., 0] - cx, pos[..., 1] - cy, pos[..., 2] - cz], axis=-1)
        rn = r[..., None]
        with np.errstate(invalid="ignore", divide="ignore"):
            radial = np.sum(v * dr, axis=-1) / np.where(rn[..., 0] > 0, rn[..., 0], 1.0)

        print(f"== {label}  ({path.name})")
        print(f"   inside : n={int(inside.sum())}  mean|u|={umag[inside].mean():.6e}  "
              f"max|u|={umag[inside].max():.6e}  mean u_r={radial[inside].mean():+.6e}")
        print(f"   free   : n={int(free.sum())}  mean|u|={umag[free].mean():.6e}  "
              f"max|u|={umag[free].max():.6e}")
        ratio = umag[inside].mean() / max(umag[free].mean(), 1e-30)
        t_res = args.radius / max(abs(radial[inside].mean()), 1e-30)
        print(f"   ratio inside/free = {ratio:.4f}   bulk |u| = {umag[free].mean():.3e}")
        print(f"   residence R/|u_r| = {t_res:.3e} ({args.velocity_unit} based)")
        verdict = "STAGNANT" if ratio < 0.05 else "ADVECTED"
        print(f"   GAS-INTERIOR {verdict}: interior/free velocity ratio {ratio:.4f}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
