"""Radial probe comparison: our shells against the of3d reference probes.

Role:
    Compare the solid and gas temperatures at the three reference probe radii
    (r = 0, 6.25 mm, 12.2 mm inside a 12.7 mm particle) between one of our
    checkpoints and `data/reference/park_macro_tga/783K/of3d/
temperature_probes_1s.csv`.

    Why this and not the CSV probes: our `TS_*_point.csv` / `TF_*_point.csv`
    sample the *nearest cell centre* (`src/LBM/sampling.py:456-458`), so on a
    1 mm grid the "surface" probe sits 0.2 mm deep on the pole and 0.7 mm deep
    on the equator (`audit 5.153.32`). The reference probe is 0.5 mm deep.
    A symmetric shell band around r = 6.25 mm is gradient-tolerant (the mid
    profile is flat) and is therefore the cleanest level comparison; the
    surface band is reported for completeness with its depth printed.

Callers:
    scripts/experiments/acceptance campaigns (audit 5.153.39); humans.

Usage:
    python scripts/experiments/radial_probe_compare.py \
        --leg g1=runs/_oi42g1/ckpt/step_0060000.npz \
        --leg sh20=runs/_shallowband/ckpt/step_0008000.npz
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

T0 = 250.0
TSCALE = 2050.0
REF = Path("data/reference/park_macro_tga/783K/of3d/temperature_probes_1s.csv")
CENTRE = (0.0265, 0.0265, 0.150)
RADIUS = 0.0127


def load_ref(path: Path) -> dict[float, dict[str, float]]:
    """Return {time_s: {...}} with the six probe columns averaged per 1 s row."""
    rows = list(csv.reader(path.open(encoding="utf-8")))
    out: dict[float, dict[str, float]] = {}
    for r in rows:
        if len(r) < 7:
            continue
        try:
            t = float(r[0])
        except ValueError:
            continue
        out[t] = {
            "gas_centre": float(r[1]),
            "gas_mid": float(r[2]),
            "gas_surface": float(r[3]),
            "solid_centre": float(r[4]),
            "solid_mid": float(r[5]),
            "solid_surface": float(r[6]),
        }
    return out


def nearest_time(ref: dict[float, dict[str, float]], t: float) -> float:
    key = min(ref, key=lambda k: abs(k - t))
    if abs(key - t) > 0.51:
        raise SystemExit(f"NO TEETH: no reference row within 0.51 s of t={t}")
    return key


def shell_stats(npz: Path, dx: float, lo: float, hi: float) -> tuple[float, float, int]:
    d = np.load(npz, allow_pickle=False)
    solid = d["solid"].astype(np.float64)
    ts = T0 + TSCALE * d["TS_S"].astype(np.float64)
    tf = T0 + TSCALE * d["TF_S"].astype(np.float64)
    nx, ny, nz = solid.shape
    cx, cy, cz = CENTRE
    x = (np.arange(nx) + 0.5) * dx - cx
    y = (np.arange(ny) + 0.5) * dx - cy
    z = (np.arange(nz) + 0.5) * dx - cz
    r = np.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2)
    m = (r >= lo) & (r < hi)
    ms = m & (solid > 1e-3)
    if ms.sum() == 0:
        raise SystemExit(f"NO TEETH: no solid cell in shell [{lo}, {hi}) for {npz}")
    w = solid[ms]
    ts_mean = float((ts[ms] * w).sum() / w.sum())
    tf_mean = float(tf[m].mean())
    return ts_mean, tf_mean, int(ms.sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True, metavar="LABEL=NPZ")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--dx-mm", type=float, default=None, help="override dx in mm")
    ap.add_argument("--ref", type=Path, default=REF)
    args = ap.parse_args()
    dx = args.dx if args.dx_mm is None else args.dx_mm * 1e-3
    ref = load_ref(args.ref)
    bands = {
        "mid": (5.75e-3, 6.75e-3),
        "surface": (11.95e-3, 12.45e-3),
    }
    print(f"reference: {args.ref}  ({len(ref)} rows)")
    print("band   leg           t[s]   ours_solid  ref_solid    d_solid   ours_gas  ref_gas    d_gas   n")
    for spec in args.leg:
        lab, _, path_s = spec.partition("=")
        npz = Path(path_s)
        t = float(npz.stem.split("_")[-1])  # step index
        t = t * 2.5e-3
        key = nearest_time(ref, t)
        e = ref[key]
        for band, (lo, hi) in bands.items():
            ts_m, tf_m, n = shell_stats(npz, dx, lo, hi)
            rs = e[f"solid_{band}"]
            rg = e[f"gas_{band}"]
            print(
                f"{band:<9}{lab:<13}{key:6.1f}  {ts_m:10.3f} {rs:10.3f} {ts_m - rs:+9.3f} "
                f"{tf_m:10.3f} {rg:9.3f} {tf_m - rg:+9.3f} {n:5d}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
