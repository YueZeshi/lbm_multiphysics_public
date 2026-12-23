"""Role: print the preregistered observables of one or more pyrolysis legs from their checkpoint frames.

Callers: audit sections 5.102, 5.104 and the twin-preregistration judgements in
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md.

Reads <leg>/ckpt/step_*.npz (or <leg>/ when the frames sit there), takes the t = 0 frame and the frame
nearest --time, and prints X_wood, X_mass, the solid-volume-weighted mean, centre and rim solid
temperatures and the rim-minus-centre gap. Segmented driving prunes old checkpoints, so when the earliest
surviving frame is later than 1 s the tool refuses to rebase X silently and asks for --baseline-wood
(the t = 0 wood inventory in kg, e.g. 5.405555e-03 for the park6 particle). It does not import the solver
and does not modify anything (R34). Missing frames, a leg with no non-zero solid, fewer than two distinct
times, or no usable baseline exit 2 (NO TEETH).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
SHELLS = (("rim", 0.0, 1.5e-3), ("mid0", 1.5e-3, 4.0e-3), ("mid1", 4.0e-3, 8.0e-3))  # depth from surface
DEFAULT_SOLID = ("wood", "intermediate", "char", "char1")
FMT = "%-14s t=%7.2f X_wood=%7.3f%% X_mass=%7.3f%% mean=%8.3f centre=%8.3f rim=%8.3f gap=%7.3f K cells=%d"


def _frames(leg):
    d = os.path.join(leg, "ckpt")
    if not os.path.isdir(d):
        d = leg
    out = []
    for path in sorted(glob.glob(os.path.join(d, "step_*.npz"))):
        try:
            t = float(np.load(path)["t"])
        except Exception:
            continue
        out.append((t, path))
    out.sort(key=lambda p: p[0])
    return out


def _geometry(shape, fmt, dx, dz, centre):
    if fmt == "3d":
        nx, ny, nz = shape
        x = (np.arange(nx) + 0.5) * dx - centre[0]
        y = (np.arange(ny) + 0.5) * dx - centre[1]
        z = (np.arange(nz) + 0.5) * dz - centre[2]
        dist = np.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2)
        vol = np.full(shape, dx * dx * dz)
        return dist, vol
    nr, nz = shape
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dz - centre[2]
    dist = np.sqrt(r[:, None] ** 2 + z[None, :] ** 2)
    vol = 2.0 * np.pi * r[:, None] * dx * dz * np.ones((1, nz))
    return dist, vol


def _species(frame, vol, names):
    d = np.load(frame)
    out = {}
    others = {}
    for key in d.files:
        if not (key.startswith("specie_") and key.endswith("_S")):
            continue
        name = key[len("specie_"):-len("_S")]
        val = float((np.asarray(d[key], float) * vol).sum())
        if name in names:
            out[name] = val
        elif abs(val) > 1e-12:
            others[name] = val
    missing = [n for n in names if n not in out]
    for name in missing:
        out[name] = 0.0
    return out, others, missing


def _baseline(frames, vol, t0, f0, baseline_wood, tag, names):
    if baseline_wood is not None:
        return float(baseline_wood)
    if t0 > 1.0:
        print(("NO TEETH: %s earliest surviving frame is t=%.3f s, so X cannot be referenced to t=0 "
               "(segmented driving prunes old checkpoints); pass --baseline-wood <kg>") % (tag, t0))
        return None
    sp0, _, _ = _species(f0, vol, names)
    if not np.isfinite(sp0["wood"]) or sp0["wood"] <= 0.0:
        print("NO TEETH: %s has no wood inventory at t=%.3f" % (tag, t0))
        return None
    return sp0["wood"]


def _report(tag, leg, fmt, dx, dz, centre, radius, t_want, tol, baseline_wood=None,
            names=DEFAULT_SOLID):
    frames = _frames(leg)
    if len(frames) < 2:
        print("NO TEETH: %s has %d frame(s) under %s" % (tag, len(frames), leg))
        return None
    t0, f0 = frames[0]
    t1, f1 = min(frames, key=lambda p: abs(p[0] - t_want))
    if abs(t1 - t_want) > tol:
        print("NO TEETH: %s nearest frame t=%.3f is outside --tol of %.3f" % (tag, t1, t_want))
        return None
    d1 = np.load(f1)
    solid = np.asarray(d1["solid"], float)
    ts = V_REF + V_SCALE * np.asarray(d1["TS_S"], float)
    dist, vol = _geometry(ts.shape, fmt, dx, dz, centre)
    w = solid * vol
    if w.sum() <= 0.0:
        print("NO TEETH: %s has no non-zero solid at t=%.3f" % (tag, t1))
        return None
    inside = dist <= radius
    if not inside.any():
        print("NO TEETH: %s has no cell inside radius %.4f" % (tag, radius))
        return None
    ic = np.unravel_index(np.argmin(np.where(inside, dist, 1e9)), dist.shape)
    w0 = _baseline(frames, vol, t0, f0, baseline_wood, tag, names)
    if w0 is None:
        return None
    sp1, others, missing = _species(f1, vol, names)
    if not np.isfinite(sp1["wood"]) or sp1["wood"] <= 0.0:
        print("NO TEETH: %s has no wood inventory at t=%.3f" % (tag, t1))
        return None
    x_wood = 1.0 - sp1["wood"] / w0
    tot1 = sum(sp1[n] for n in names)
    x_mass = 1.0 - tot1 / w0
    if others:
        print("NOTE %s: %d species field(s) exist but are not counted as solid (%s); pass "
              "--solid-species to include them" % (tag, len(others), ", ".join(
                  "%s=%.4e" % kv for kv in sorted(others.items()))))
    if missing:
        print("NOTE %s: solid species %s absent from the frame, counted as 0" % (tag, ", ".join(missing)))
    row = {
        "tag": tag,
        "t": t1,
        "x_wood": 100.0 * x_wood,
        "x_mass": 100.0 * x_mass,
        "mean": float((w * ts).sum() / w.sum()),
        "centre": float(ts[ic]),
        "cells": int((solid > 0).sum()),
    }
    depth = radius - dist
    for name, lo, hi in SHELLS:
        m = (depth >= lo) & (depth < hi)
        ww = w[m]
        row[name] = float((ww * ts[m]).sum() / ww.sum()) if ww.sum() > 0 else float("nan")
    row["gap"] = row["rim"] - row["centre"]
    print(FMT % (row["tag"], row["t"], row["x_wood"], row["x_mass"], row["mean"], row["centre"],
                 row["rim"], row["gap"], row["cells"]))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:FMT:DX:DZ (FMT = 3d | ax)")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=1.0)
    ap.add_argument("--radius", type=float, default=0.0125)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--baseline-wood", type=float, default=None,
                    help="t=0 wood inventory in kg when old frames were pruned")
    ap.add_argument("--solid-species", default=",".join(DEFAULT_SOLID),
                    help="comma list of species that count as solid in X_mass (default %s)"
                         % ",".join(DEFAULT_SOLID))
    args = ap.parse_args(argv)
    rows = []
    for spec in args.leg:
        if "=" not in spec:
            print("NO TEETH: --leg needs LABEL=DIR:FMT:DX:DZ, got %r" % spec)
            return 2
        tag, rest = spec.split("=", 1)
        parts = rest.split(":")
        if len(parts) != 4:
            print("NO TEETH: --leg %r needs four colon fields (DIR:FMT:DX:DZ)" % spec)
            return 2
        leg, fmt, dx, dz = parts[0], parts[1], float(parts[2]), float(parts[3])
        if fmt not in ("3d", "ax"):
            print("NO TEETH: --leg %r has FMT=%r, expected 3d or ax" % (spec, fmt))
            return 2
        names = tuple(n.strip() for n in args.solid_species.split(",") if n.strip())
        if not names:
            print("NO TEETH: --solid-species is empty")
            return 2
        row = _report(tag, leg, fmt, dx, dz, args.centre, args.radius, args.time, args.tol,
                      args.baseline_wood, names)
        if row is not None:
            rows.append(row)
    if not rows:
        print("NO TEETH: no leg produced a reading")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
