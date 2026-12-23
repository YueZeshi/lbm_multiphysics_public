"""30 s comparison: 3D fixed-temperature tube wall vs the ax tube vs the 3D box.

README 8.81. Three legs that differ only in cross-section and wall treatment:

* ax tube   runs/park6_six/T783_ax30   cylinder, wall at r = 26.5 mm, solidInteriorTemperature wallBC
* 3D box    runs/park6_six/T783_3d30   53 x 53 x 300 box, four fixedValue 783 K fluid walls
* 3D tube   runs/_tube/_fw30           53 x 53 x 300, STL tube + geometry.tube.fixedWall: 783.0

Every number comes from the sampler CSVs of those runs at the same t, and the script prints the
time it actually used, so a sampler that drifts off the target cannot pass silently. The wall-drift
leg reads the last checkpoint and checks the flagged cells still sit on the stamped temperature;
the geometry leg measures the effective bore radius against the ax radius (one cell tolerance,
README 8.72 acceptance b).

Usage:
    python scripts/experiments/tube_vs_ax_30s.py [--t 30] [--wall-k 783]

exit 0 = table printed and both extra legs inside tolerance, 1 = a leg out of tolerance,
2 = NO TEETH (missing run, no row at or under --t, non-finite field, checkpoint lacks arrays).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

LEGS = (
    ("ax tube", "runs/park6_six/T783_ax30/T783"),
    ("3D box", "runs/park6_six/T783_3d30/T783"),
    ("3D tube", "runs/_tube/_fw30/T783"),
)

SERIES = (
    ("TS_center [K]", "TS_center_point.csv"),
    ("TS_surface [K]", "TS_surface_point.csv"),
    ("TF_center [K]", "TF_center_point.csv"),
    ("TF_surface [K]", "TF_surface_point.csv"),
    ("wood_S [-]", "wood_S_global_integral.csv"),
    ("char_S [-]", "char_S_global_integral.csv"),
    ("tar_S [-]", "tar_S_global_integral.csv"),
    ("syngas_S [-]", "syngas_S_global_integral.csv"),
)


def _series(path):
    """Return [(t, value)] from a sampler CSV, skipping the comment and header lines."""
    rows = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    data = []
    for ln in rows:
        if ln.startswith("#"):
            continue
        parts = ln.split(",")
        if len(parts) < 2:
            continue
        try:
            data.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue  # the "t (s),name" header line
    return data


def _value_at(path, t_target):
    """Last sample at or before t_target, so a partial run still yields a comparable row."""
    if not path.is_file():
        return None
    picked = None
    for t, v in _series(path):
        if t <= t_target + 1.0e-9:
            picked = (t, v)
    return picked


def _last_ckpt(ckpt_dir):
    files = sorted(ckpt_dir.glob("step_*.npz"))
    return files[-1] if files else None


def _wall_drift(ckpt_dir, wall_k, v_ref, v_scale):
    last = _last_ckpt(ckpt_dir)
    if last is None:
        return None
    with np.load(last) as d:
        if "TS_S" not in d.files or "solid" not in d.files or "TF_S" not in d.files:
            return None
        ts_s = np.asarray(d["TS_S"], dtype=np.float64)
        tf_s = np.asarray(d["TF_S"], dtype=np.float64)
        solid = np.asarray(d["solid"], dtype=np.float64)
    wall = solid >= 1.0
    if not wall.any() or not np.isfinite(ts_s).all() or not np.isfinite(tf_s).all():
        return None
    temp = v_ref + ts_s * v_scale
    return {
        "file": last.name,
        "cells": int(wall.sum()),
        "mean": float(temp[wall].mean()),
        "lo": float(temp[wall].min()),
        "hi": float(temp[wall].max()),
        "drift": float(np.abs(temp[wall] - wall_k).max()),
    }


def _bore_radius(ckpt_dir, dx):
    last = _last_ckpt(ckpt_dir)
    if last is None:
        return None
    with np.load(last) as d:
        if "solid" not in d.files:
            return None
        solid = np.asarray(d["solid"], dtype=np.float64)
    mid = solid[:, :, solid.shape[2] // 2]
    n_gas = int((mid < 1.0).sum())
    return float(np.sqrt(n_gas * dx * dx / np.pi))


def main(argv=None):
    ap = argparse.ArgumentParser(description="30 s tube vs ax comparison (README 8.81)")
    ap.add_argument("--t", type=float, default=30.0)
    ap.add_argument("--wall-k", type=float, default=783.0)
    ap.add_argument("--v-ref", type=float, default=250.0)
    ap.add_argument("--v-scale", type=float, default=2050.0)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--ax-radius", type=float, default=0.0265)
    ap.add_argument("--drift-tol", type=float, default=1.0e-3)
    ap.add_argument("--ax-dir", default=None,
                    help="run root of the ax leg (default: runs/park6_six/T783_ax30)")
    ap.add_argument("--box-dir", default=None,
                    help="run root of the 3D box leg (default: runs/park6_six/T783_3d30)")
    ap.add_argument("--tube-dir", default="runs/_tube/_fw30",
                    help="sampler directory of the 3D tube leg (default: the archived 2026-11-17 leg)")
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint directory of the 3D tube leg (default: <tube-dir>/ckpt)")
    args = ap.parse_args(argv)
    if args.ckpt is None:
        args.ckpt = str(Path(args.tube_dir) / "ckpt")

    table = {}
    used = {}
    tube_sampler = str(Path(args.tube_dir) / "T783")
    overrides = {
        "ax tube": str(Path(args.ax_dir) / "T783") if args.ax_dir else None,
        "3D box": str(Path(args.box_dir) / "T783") if args.box_dir else None,
        "3D tube": tube_sampler,
    }
    legs = [(label, overrides[label] or rel) for label, rel in LEGS]
    print("legs: " + ", ".join("%s=%s" % (label, rel) for label, rel in legs))
    for label, rel in legs:
        for name, fname in SERIES:
            hit = _value_at(Path(rel) / fname, args.t)
            if hit is None:
                print(f"NO TEETH: {label} has no sample at or under t={args.t} for {fname}")
                return 2
            used.setdefault(label, hit[0])
            table[(label, name)] = hit[1]

    print("t target %.3f s; sampled t used: " % args.t
          + ", ".join("%s=%.3f s" % (k, v) for k, v in used.items()))
    print()
    head = "%-16s%12s%12s%12s%10s%10s" % ("quantity", "ax tube", "3D box", "3D tube",
                                          "tube-ax", "box-ax")
    print(head)
    print("-" * len(head))
    for name, _ in SERIES:
        ax = table[("ax tube", name)]
        box = table[("3D box", name)]
        tube = table[("3D tube", name)]
        print("%-16s%12.6g%12.6g%12.6g%10.3f%10.3f" % (name, ax, box, tube,
                                                       tube - ax, box - ax))

    rc = 0
    print()
    drift = _wall_drift(Path(args.ckpt), args.wall_k, args.v_ref, args.v_scale)
    if drift is None:
        print("NO TEETH: checkpoint has no solid / TS_S / TF_S / finite fields")
        return 2
    print("wall drift on %s: %d cells, T = %.6f .. %.6f K (mean %.6f), max drift %.3e K"
          % (drift["file"], drift["cells"], drift["lo"], drift["hi"], drift["mean"],
             drift["drift"]))
    if drift["drift"] > args.drift_tol:
        print("FAIL: the stamped wall drifted more than %.1e K" % args.drift_tol)
        rc = 1

    radius = _bore_radius(Path(args.ckpt), args.dx)
    if radius is None:
        print("NO TEETH: checkpoint has no solid array, cannot measure the bore")
        return 2
    err = abs(radius - args.ax_radius)
    print("effective bore radius %.6f m vs ax %.6f m: error %.3e m (%.2f %% of one cell)"
          % (radius, args.ax_radius, err, 100.0 * err / args.dx))
    if err > args.dx:
        print("FAIL: the voxelised bore is more than one cell off the ax radius")
        rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
