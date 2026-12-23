"""Compare the 3D and ax solid-temperature PROFILES at the same instant.

The two-point judgement (surface + centre) says *how much* the fields differ; a profile
says *where*.  For each side we take the sphere-mid plane and print

    T(r)  at z = 150 mm   (from the sphere axis outward)
    T(z)  at r = 0 mm     (from the inlet face through the sphere to the outlet)

with ax reconstructed as `T = tref + S*tscale` and `r_i = (i+0.5)*dx` (R29), and the 3D
side sampled at cell centres `(i+0.5)*dx`, axis at the sphere centre (26, 26, 150).

Usage: python scripts/experiments/profile_compare_150.py \
          --3d runs/park6_six/T783_3d150/ckpt/step_0060000.npz \
          --ax runs/_axT150/ckpt/step_0060000.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def temperature(path: Path, tref: float, tscale: float) -> np.ndarray:
    with np.load(path) as fh:
        s = np.array(fh["TS_S"], dtype=np.float64)
        if "TS_v_ref" in fh.files and "TS_v_scale" in fh.files:
            return np.array(fh["TS_v_ref"]) + s * np.array(fh["TS_v_scale"])
    return tref + s * tscale


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--3d", dest="side3d", required=True)
    ap.add_argument("--ax", required=True)
    ap.add_argument("--tref", type=float, default=250.0)
    ap.add_argument("--tscale", type=float, default=2050.0)
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--z-mid", type=int, default=150, help="sphere-mid axial index")
    args = ap.parse_args(argv)

    for tag, path in (("3D", args.side3d), ("ax", args.ax)):
        if not Path(path).exists():
            print(f"NO TEETH: missing {tag} archive {path}")
            return 2
    t3d = temperature(Path(args.side3d), args.tref, args.tscale)
    tax = temperature(Path(args.ax), args.tref, args.tscale)
    if t3d.ndim != 3 or tax.ndim != 2:
        print(f"NO TEETH: unexpected shapes 3D {t3d.shape}, ax {tax.shape}")
        return 2

    nx = t3d.shape[0]
    cx = nx // 2
    z = args.z_mid

    print(f"# radial profile, T(r) at the sphere mid-plane (z index {z})\n")
    print("| r [mm] | T ax [K] | T 3D [K] | Δ [K] |")
    print("|---|---|---|---|")
    for r_idx in range(0, nx // 2 + 1):
        if r_idx >= tax.shape[0]:
            break
        hi = cx + r_idx
        if hi >= nx:
            break
        r_mm = (r_idx + 0.5) * args.dx * 1e3
        print(f"| {r_mm:5.1f} | {tax[r_idx, z]:7.2f} | {t3d[hi, cx, z]:7.2f} | "
              f"{t3d[hi, cx, z] - tax[r_idx, z]:+6.2f} |")

    print("\n# axial profile, T(z) on the sphere axis\n")
    print("| z [mm] | T ax [K] | T 3D [K] | Δ [K] |")
    print("|---|---|---|---|")
    for k in range(0, t3d.shape[2], 10):
        print(f"| {(k + 0.5) * args.dx * 1e3:6.1f} | {tax[0, k]:7.2f} | {t3d[cx, cx, k]:7.2f} | "
              f"{t3d[cx, cx, k] - tax[0, k]:+6.2f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
