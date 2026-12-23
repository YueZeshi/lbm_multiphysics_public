"""Measure the gas/solid contact area a leg actually resolves [m^2].

Role: the park6 twins put the SAME modelled exchanger on the solid
(`sum exchangeSurface*V` is bit-identical), yet 3D sends 5-9 pp more of the solid
enthalpy through the un-modelled interface transport channel (audit 5.27).  That
channel lives on the gate<->gas contact faces, so its conductance should scale with
the contact area the mesh resolves.  This script counts those faces and the solid
volume they wrap, per format and per dx, so the transport share can be checked
against a geometry number instead of an impression.
Callers: scripts/experiments/park6_channel_budget.py discussions, README 8.120,
tests/core/test_park6_interface_area.py.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

FLOOR = 1.0e-12


def load_solid(path):
    with np.load(path, allow_pickle=False) as d:
        solid = np.asarray(d["solid"], dtype=np.float64)
        t = float(np.asarray(d["t"]).ravel()[0])
    return solid, t


def pick_frame(root, t):
    """Return the frame closest to t seconds (a leg may have pruned its first frame)."""
    best = None
    for path in sorted(glob.glob(os.path.join(root, "*.npz")) +
                       glob.glob(os.path.join(root, "ckpt", "*.npz"))):
        _, got = load_solid(path)
        if best is None or abs(got - t) < abs(best[0] - t):
            best = (got, path)
    return best


def cell_volume(shape, dx, fmt):
    if fmt == "3d":
        return np.full(shape, dx ** 3)
    r = (np.arange(shape[0]) + 0.5) * dx
    return np.broadcast_to((2.0 * np.pi * r * dx * dx)[:, None], shape)


def _contact_pairs(a, b, area):
    """Faces where exactly one side is a gate cell (0 < solid < 1) and the other is gas."""
    gate_a = (a > FLOOR) & (a < 1.0 - FLOOR)
    gate_b = (b > FLOOR) & (b < 1.0 - FLOOR)
    gas_a = a <= FLOOR
    gas_b = b <= FLOOR
    hit = (gate_a & gas_b) | (gate_b & gas_a)
    return float((hit * area).sum())


def contact_area(solid, dx, fmt="3d"):
    """Total gate<->gas face area [m^2], each face counted once."""
    if fmt == "3d":
        area = dx * dx
        total = 0.0
        for axis in range(3):
            a = np.take(solid, range(solid.shape[axis] - 1), axis=axis)
            b = np.take(solid, range(1, solid.shape[axis]), axis=axis)
            total += _contact_pairs(a, b, area)
        return total
    nr, nz = solid.shape
    total = 0.0
    if nr > 1:
        r_face = (np.arange(1, nr) * dx)[:, None]
        rad_area = 2.0 * np.pi * r_face * dx
        total += _contact_pairs(solid[:-1, :], solid[1:, :], rad_area)
    if nz > 1:
        r_c = ((np.arange(nr) + 0.5) * dx)[:, None]
        ax_area = 2.0 * np.pi * r_c * dx
        total += _contact_pairs(solid[:, :-1], solid[:, 1:], ax_area)
    return total


def solid_volume(solid, dx, fmt="3d"):
    return float((solid.clip(0.0, 1.0) * cell_volume(solid.shape, dx, fmt)).sum())


def leg_row(root, label, dx, fmt, t=0.0):
    got = pick_frame(root, t)
    if got is None:
        print("%-8s  (no frame under %s)" % (label, root))
        return None
    at, path = got
    solid, _ = load_solid(path)
    area = contact_area(solid, dx, fmt)
    vol = solid_volume(solid, dx, fmt)
    row = dict(label=label, t=at, area=area, vsolid=vol,
               per_volume=area / vol if vol > 0.0 else float("nan"),
               frame=os.path.basename(path))
    print("%-8s  t=%7.2f s  contact %10.4e m2  V_solid %10.4e m3  A/V %10.4e 1/m  [%s]"
          % (label, at, area, vol, row["per_volume"], row["frame"]))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", action="append", default=[],
                    help="LABEL=DIR:dx:fmt -- e.g. ax1.0=runs/.../ckpt:0.001:ax"
                         " (fmt is 3d or ax; png layouts differ, so it is explicit)")
    ap.add_argument("--t", type=float, default=0.0,
                    help="frame time to read [s]; the closest frame wins")
    ap.add_argument("--ref", default=None,
                    help="LABEL to divide the others by (contact area ratio, A/V ratio)")
    args = ap.parse_args()
    if not args.leg:
        print("NO TEETH: give at least one --leg LABEL=DIR:dx:fmt")
        return 2
    rows = []
    for spec in args.leg:
        label, rest = spec.split("=", 1)
        parts = rest.split(":")
        if len(parts) != 3:
            print("NO TEETH: --leg wants LABEL=DIR:dx:fmt, got %r" % spec)
            return 2
        path, dx_s, fmt = parts
        if fmt not in ("3d", "ax"):
            print("NO TEETH: unknown format %r (want 3d or ax)" % fmt)
            return 2
        row = leg_row(path, label, float(dx_s), fmt, args.t)
        if row is not None:
            rows.append(row)
    if len(rows) < 2:
        print("NO TEETH: fewer than two legs produced a reading")
        return 2
    ref = rows[0]
    if args.ref:
        match = [r for r in rows if r["label"] == args.ref]
        if not match:
            print("NO TEETH: --ref %r is not among the legs" % args.ref)
            return 2
        ref = match[0]
    print("")
    print("%-8s %12s %12s" % ("leg", "A/A_ref", "(A/V)/(A/V)_ref"))
    for row in rows:
        print("%-8s %12.4f %12.4f"
              % (row["label"], row["area"] / ref["area"],
                 row["per_volume"] / ref["per_volume"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
