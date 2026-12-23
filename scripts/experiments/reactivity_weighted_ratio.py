"""Integrate the configured Arrhenius factor over each side's own temperature field.

Purpose: decide whether the 3D-vs-ax conversion gap is *the same kinetics evaluated on
a hotter field* or a different kinetics.  For each side we take the solid cells of the
150 s checkpoint, reconstruct T from the capacity band, and compute

    R_w = sum_cells  w_cell * exp(-Ea / (R T))

with Ea read from the case's own reaction list.  Weights are essential: the 3D archive
stores every cell of the box (w = 1), while the ax archive stores the (r, z) half-plane
and every cell is a torus (w = 2*pi*r_i*dr*dz, r_i = (i+0.5)*dx per R29).  Summing
unweighted cell counts instead would compare 10138 box cells with 278 ring cells.

Usage: python scripts/experiments/reactivity_weighted_ratio.py --ea 148000 \
          --3d runs/park6_six/T783_3d150/ckpt/step_0060000.npz \
          --ax runs/_axT150/ckpt/step_0060000.npz --x-ratio 1.899
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

R_GAS = 8.31446261815324


def _temperature(npz: dict[str, np.ndarray], tref: float, tscale: float) -> np.ndarray:
    """Rebuild T from whatever the archive stores for the scalar band."""
    for lo_key, hi_key in (("TS_v_ref", "TS_v_scale"), ("T_v_ref", "T_v_scale")):
        if lo_key in npz and hi_key in npz:
            return npz[lo_key] + npz["TS_S"] * npz[hi_key]
    if "TS" in npz:
        return npz["TS"].astype(np.float64)
    if "TS_S" in npz:
        return tref + npz["TS_S"].astype(np.float64) * tscale
    raise KeyError(f"no temperature representation in {sorted(npz)}")


def _weights(shape: tuple[int, ...], dx: float) -> np.ndarray:
    """Per-cell measure in m^3: dx^3 for the 3D box, 2*pi*r*dr*dz for the ax half-plane."""
    if len(shape) == 2:
        nr = shape[0]
        r = (np.arange(nr, dtype=np.float64) + 0.5) * dx
        ring = (2.0 * np.pi * r * dx * dx)[:, None]
        return np.broadcast_to(ring, shape).copy()
    return np.full(shape, dx ** 3, dtype=np.float64)


def weighted(
    state: dict[str, np.ndarray], ea: float, tref: float, tscale: float, dx: float
) -> tuple[float, int, float, float]:
    temp = _temperature(state, tref, tscale).astype(np.float64)
    solid = state["solid"].astype(np.float64)
    mask = solid > 0.0
    if not np.any(mask):
        return 0.0, 0, 0.0, 0.0
    w = _weights(temp.shape, dx)
    t = temp[mask]
    factor = np.exp(-ea / (R_GAS * np.maximum(t, 1.0)))
    volume = float((w[mask]).sum())
    return float((w[mask] * factor).sum()), int(mask.sum()), float(t.max()), volume


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ea", type=float, required=True, help="activation energy [J/mol]")
    ap.add_argument("--3d", dest="side3d", required=True)
    ap.add_argument("--ax", required=True)
    ap.add_argument("--x-ratio", type=float, default=None, help="observed X(3D)/X(ax)")
    ap.add_argument("--tref", type=float, default=250.0, help="band low end [K]")
    ap.add_argument("--tscale", type=float, default=2050.0, help="band width [K]")
    ap.add_argument("--dx", type=float, default=1e-3, help="cell size [m]")
    args = ap.parse_args(argv)
    out: dict[str, float] = {}
    for tag, path in (("3D", args.side3d), ("ax", args.ax)):
        p = Path(path)
        if not p.exists():
            print(f"NO TEETH: missing {tag} checkpoint {p}")
            return 2
        with np.load(p) as fh:
            state = {k: np.array(fh[k]) for k in fh.files}
        total, cells, tmax, volume = weighted(state, args.ea, args.tref, args.tscale, args.dx)
        out[tag] = total
        print(f"{tag}: solid cells {cells}, solid volume {volume * 1e9:.1f} mm^3, "
              f"T max {tmax:.2f} K, Rw {total:.6e}")
    if out["ax"] <= 0.0:
        print("NO TEETH: ax reactivity is zero")
        return 2
    ratio = out["3D"] / out["ax"]
    print(f"\nreactivity-weighted ratio (3D/ax) = {ratio:.3f}")
    if args.x_ratio:
        print(f"observed X ratio                 = {args.x_ratio:.3f}")
        print(f"agreement                        = {ratio / args.x_ratio:.3f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
