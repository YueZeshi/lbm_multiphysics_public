"""Per-depth solid mass book (rhos against rhos_ref) on a 3D checkpoint frame.

Role:
    Prints how much of the solid inventory each depth shell has lost and, next to it,
    the two capacity books (cp_mix*rhos vs cp_mix*rhos_ref).  The point it answers is
    whether a capacity-book switch (design 8.33, capacityReference / constant cp) can
    move a frame at all: where rhos == rhos_ref to the last digit the two books are the
    same number and the switch is a no-op (audit 5.153.42.1).

Callers:
    operator (acceptance work, audit 5.153); imported by nothing.

Usage:
    python scripts/experiments/depth_mass_book.py FRAME.npz [tag] [--dx 1e-3]
        [--centre X,Y,Z] [--radius 0.0127]

Reads only keys that every 3D checkpoint carries (solid, rhos, rhos_ref); a frame with
no rhos_ref is refused instead of silently reporting a zero reference.
"""
import argparse
import os

import numpy as np

V_REF, V_SCALE = 250.0, 2050.0
CP = {"wood": 1800.0, "intermediate": 1054.0, "char": 1054.0, "moisture": 0.0}
SPECIES = ("wood", "intermediate", "char", "moisture")
BANDS = [(0.0, 1.0e-3), (0.0, 3.0e-3), (3.0e-3, 6.0e-3), (6.0e-3, 12.7e-3)]


def parse_centre(text):
    parts = [float(v) for v in text.split(",")]
    if len(parts) != 3:
        raise SystemExit("--centre needs three comma-separated values, got %r" % text)
    return tuple(parts)


def shells(shape, dx, centre, radius):
    nx, ny, nz = shape
    ax = (np.arange(nx) + 0.5) * dx - centre[0]
    ay = (np.arange(ny) + 0.5) * dx - centre[1]
    az = (np.arange(nz) + 0.5) * dx - centre[2]
    r = np.sqrt(ax[:, None, None] ** 2 + ay[None, :, None] ** 2 + az[None, None, :] ** 2)
    return radius - r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("frame")
    ap.add_argument("tag", nargs="?", default=None)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--centre", default="0.0265,0.0265,0.150")
    ap.add_argument("--radius", type=float, default=0.0127)
    args = ap.parse_args(argv)
    if not os.path.isfile(args.frame):
        raise SystemExit("no such frame: %s" % args.frame)
    centre = parse_centre(args.centre)
    tag = args.tag or os.path.basename(args.frame)
    with np.load(args.frame, allow_pickle=False) as d:
        for key in ("solid", "rhos", "rhos_ref"):
            if key not in d.files:
                raise SystemExit("frame %s has no %r key; refusing to invent a reference"
                                 % (args.frame, key))
        solid = np.asarray(d["solid"], dtype=float)
        rhos = np.asarray(d["rhos"], dtype=float)
        rref = np.asarray(d["rhos_ref"], dtype=float)
        mass_sp = None
        if all("specie_%s_S" % s in d.files for s in SPECIES):
            mass_sp = {s: np.asarray(d["specie_%s_S" % s], dtype=float) for s in SPECIES}
            ts = V_REF + V_SCALE * np.asarray(d["TS_S"], dtype=float)
        else:
            ts = None
    depth = shells(solid.shape, args.dx, centre, args.radius)
    live = solid > 0
    cell = args.dx ** 3
    g0 = float(rhos[live].sum() * cell)
    g1 = float(rref[live].sum() * cell)
    print("== %s  m0(rhos_ref)=%.6e kg  m(rhos)=%.6e kg  loss=%.4f %%"
          % (tag, g1, g0, 100.0 * (1.0 - g0 / g1) if g1 else float("nan")))
    if mass_sp is not None:
        mm = float(sum(v[live].sum() for v in mass_sp.values()) * cell)
        print("   species sum (wood+intermediate+char+moisture) = %.6e kg  (rhos/species = %.6f)"
              % (mm, g0 / mm if mm else float("nan")))
    for lo, hi in BANDS:
        m = live & (depth >= lo) & (depth < hi)
        n = int(m.sum())
        if not n:
            continue
        a = float(rhos[m].sum() * cell)
        b = float(rref[m].sum() * cell)
        if mass_sp is not None:
            cp = np.zeros(n)
            mass = np.zeros(solid.shape)
            for s in SPECIES:
                mass = mass + mass_sp[s]
            denom = np.maximum(mass, 1e-30)
            cp = np.zeros(solid.shape)
            for s in SPECIES:
                cp += CP[s] * mass_sp[s]
            cp = np.where(mass > 1e-20, cp / denom, CP["char"])
            c_inst = float((cp * rhos)[m].sum() * cell)
            c_ref = float((cp * rref)[m].sum() * cell)
            ratio = c_inst / c_ref if c_ref else float("nan")
            print("   depth %4.1f-%5.1f mm  n=%6d  rhos=%.5e  rhos_ref=%.5e  loss=%7.4f %%"
                  "  C_inst=%.4f  C_ref=%.4f  ratio=%.4f  T=%.2f"
                  % (lo * 1e3, hi * 1e3, n, a, b,
                     100.0 * (1.0 - a / b) if b else float("nan"), c_inst, c_ref, ratio,
                     float(ts[m].mean())))
        else:
            print("   depth %4.1f-%5.1f mm  n=%6d  rhos=%.5e  rhos_ref=%.5e  loss=%7.4f %%"
                  % (lo * 1e3, hi * 1e3, n, a, b, 100.0 * (1.0 - a / b) if b else float("nan")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
