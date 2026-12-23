"""Role: split the cross-format particle-mean temperature delta into a
    temperature term and a solid-volume bookkeeping term, band by band.

Callers: audit `docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md`
    `§5.113.6` (the 1.0 / 0.80 mm table), and the 0.66 mm judgement that
    wants the temperature term reported instead of the raw mean.

Why
---
The particle mean is a solid-volume weighted temperature.  Two
discretizations hand the same physical sphere different amounts of
`solid*V` to different temperature bands, so a difference of the means
mixes physics with bookkeeping:

    dTbar = sum_b wbar_b * dT_b + sum_b dw_b * Tbar_b ,  sum_b dw_b = 0

The first term shrinks with refinement (2.07 -> 1.12 K between 1.0 and
0.80 mm), the second grows (0.65 -> 1.55 K), which is why the raw mean sat
near 2.7 K and looked like a plateau.  Report both; never quote the mean
alone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
CENTRE = (0.0265, 0.0265, 0.150)
DEFAULT_BANDS = ((0.5995, 0.6005), (0.30, 0.5995), (0.10, 0.30), (0.0, 0.10))


def no_teeth(message: str):
    """Print a NO TEETH diagnosis and exit 2 (a bare SystemExit(str) exits 1)."""
    print(message, file=sys.stderr)
    raise SystemExit(2)


def frames(directory: Path):
    """(step, path) pairs, ignoring half-written temps (see run_segmented)."""
    out = []
    for path in sorted(directory.glob("step_*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        try:
            out.append((int(path.stem.split("_")[1]), path))
        except (IndexError, ValueError):
            continue
    return out


def pick(directory: Path, t_want: float, dt: float, tol: float) -> Path:
    """Frame nearest `t_want` seconds; NO TEETH when none is close enough."""
    rows = frames(directory)
    if not rows:
        raise SystemExit(f"NO TEETH: no step_*.npz in {directory}")
    step, path = min(rows, key=lambda r: abs(r[0] * dt - t_want))
    err = abs(step * dt - t_want)
    if err > tol:
        raise SystemExit(
            f"NO TEETH: nearest frame {path.name} is t={step * dt:.4f} s, "
            f"{err:.4f} s from {t_want}")
    return path


def load(path: Path, fmt: str, dx: float, centre, radius: float):
    """Temperature, solid fraction, radius, cell volumes, particle mask."""
    with np.load(path) as data:
        T = V_REF + V_SCALE * np.asarray(data["TS_S"], dtype=np.float64)
        S = np.asarray(data["solid"], dtype=np.float64)
    cx, cy, cz = centre
    if fmt == "3d":
        nx, ny, nz = T.shape
        xs = (np.arange(nx) + 0.5) * dx - cx
        ys = (np.arange(ny) + 0.5) * dx - cy
        zs = (np.arange(nz) + 0.5) * dx - cz
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        r = np.sqrt(X * X + Y * Y + Z * Z)
        vol = np.full(T.shape, dx ** 3)
    else:
        nr, nz = T.shape
        rr = (np.arange(nr) + 0.5) * dx
        zs = (np.arange(nz) + 0.5) * dx - cz
        r = np.sqrt(rr[:, None] ** 2 + zs[None, :] ** 2)
        vol = (2 * np.pi * rr * dx * dx)[:, None] * np.ones((1, nz))
    env = (r <= radius) & (S > 1e-6)
    return T, S, r, vol, env


def decompose(tag: str, a, b, bands, radius: float, centre):
    """Per-band table plus the two terms; returns (temperature, weight)."""
    (path_a, fmt_a, dx_a), (path_b, fmt_b, dx_b) = a, b
    Ta, Sa, _, Va, ea = load(path_a, fmt_a, dx_a, centre, radius)
    Tb, Sb, _, Vb, eb = load(path_b, fmt_b, dx_b, centre, radius)
    if ea.sum() == 0 or eb.sum() == 0:
        raise SystemExit(f"NO TEETH: {tag} has no solid cells in the particle")
    wa = Sa * Va
    wb = Sb * Vb
    ta = wa[ea].sum()
    tb = wb[eb].sum()
    ma3 = np.sum(Ta[ea] * wa[ea]) / ta
    ma_ax = np.sum(Tb[eb] * wb[eb]) / tb
    if tag:
        print(tag)
    print(f"  particle mean 3d {ma3:.4f}  ax {ma_ax:.4f}  d {ma_ax - ma3:+.4f}")
    temp_term = 0.0
    weight_term = 0.0
    for lo, hi in bands:
        ma = ea & (Sa >= lo) & (Sa <= hi)
        mb = eb & (Sb >= lo) & (Sb <= hi)
        wa_b = wa[ma].sum() / ta
        wb_b = wb[mb].sum() / tb
        Ta_b = np.sum(Ta[ma] * wa[ma]) / wa[ma].sum() if ma.sum() else 0.0
        Tb_b = np.sum(Tb[mb] * wb[mb]) / wb[mb].sum() if mb.sum() else 0.0
        tt = 0.5 * (wa_b + wb_b) * (Tb_b - Ta_b)
        wt = (wb_b - wa_b) * 0.5 * (Ta_b + Tb_b)
        temp_term += tt
        weight_term += wt
        head = f"    S {lo:5.3f}-{hi:5.3f}"
        print(head + f"  w3d {wa_b:.4f} wax {wb_b:.4f}"
              + f"  Ts3d {Ta_b:7.2f} Tsax {Tb_b:7.2f}  dTs {Tb_b - Ta_b:+6.2f}"
              + f" | temp {tt:+6.3f}  weight {wt:+6.3f}")
    print(f"  decomposition: temperature {temp_term:+.4f}"
          f"  weight {weight_term:+.4f}  sum {temp_term + weight_term:+.4f}")
    return temp_term, weight_term


def _leg(text: str):
    """DIR:FMT:DX_MM -> (Path, fmt, dx in metres)."""
    parts = text.split(":")
    if len(parts) != 3:
        raise SystemExit(f"bad --leg {text!r}; expected DIR:3d|ax:DX_MM")
    directory, fmt, dx_mm = parts
    if fmt not in ("3d", "ax"):
        raise SystemExit(f"bad --leg {text!r}; format must be 3d or ax")
    return Path(directory), fmt, float(dx_mm) * 1e-3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", required=True,
                    help="LABEL=LEG3D,LEGAX with legs as DIR:3d|ax:DX_MM")
    ap.add_argument("--time", type=float, default=None,
                    help="physical seconds; default = latest frame")
    ap.add_argument("--dt", type=float, default=0.0025)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--centre", nargs=3, type=float, default=list(CENTRE))
    ap.add_argument("--radius", type=float, default=0.0127)
    args = ap.parse_args(argv)
    label, _, legs = args.pair.partition("=")
    if "," not in legs:
        raise SystemExit("bad --pair; expected LABEL=DIR:3d:DX,DIR:ax:DX")
    leg_a, leg_b = (_leg(p) for p in legs.split(","))
    if args.time is not None:
        leg_a = (pick(leg_a[0], args.time, args.dt, args.tol),) + leg_a[1:]
        leg_b = (pick(leg_b[0], args.time, args.dt, args.tol),) + leg_b[1:]
    decompose(label, leg_a, leg_b, DEFAULT_BANDS, args.radius, tuple(args.centre))
    return 0


if __name__ == "__main__":
    sys.exit(main())
