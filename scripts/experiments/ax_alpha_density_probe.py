"""Trace the instantaneous apparent density `rhos` of the solid at the particle centre.

Role:
    Evidence for the alpha-basis question: `derived` computes
    `D = k/(cp*rhos)` with the *instantaneous* apparent density, which falls as
    pyrolysis consumes mass, so the derived diffusivity grows ~1/rhos even when
    k and cp barely move.
Callers: operator (2026-10-22 solid-conduction investigation).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_alpha_density_probe.py <ckpt_dir> [--z-cell 150]
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
RHOS_0 = 630.0  # kg/m3 apparent (Zuk Table 6, porosity 0.4, matrix 1050)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir", type=pathlib.Path)
    ap.add_argument("--z-cell", type=int, default=150, help="axial cell at the sphere mid-plane")
    args = ap.parse_args()

    files = sorted(args.ckpt_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"no checkpoints under {args.ckpt_dir}")
    print(f"CKPT DIR  {args.ckpt_dir.as_posix()}  ({len(files)} frames)")
    print(f"{'t [s]':>8}{'rhos_axis':>12}{'rhos_max':>10}{'alpha_rel':>11}{'solid_axis':>12}")
    for f in files:
        z = np.load(f, allow_pickle=True)
        t = float(np.asarray(z["t"]).ravel()[0]) if "t" in z.files else float("nan")
        rhos = np.asarray(z["rhos"], float)
        solid = np.asarray(z["solid"], float)
        axis = rhos[0, args.z_cell]
        s_axis = solid[0, args.z_cell]
        rel = RHOS_0 / axis if axis > 0 else float("nan")
        print(f"{t:8.1f}{axis:12.2f}{rhos.max():10.1f}{rel:11.2f}{s_axis:12.4f}")
    print("\nalpha_rel = rhos(t=0)/rhos(t): the 1/rhos factor alone;")
    print("k also drops 0.25->0.20 and cp 2400->1500 during charring, so the true")
    print("alpha(t)/alpha(0) is alpha_rel * (k/k0) * (cp0/cp) (<=1.6x extra).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
