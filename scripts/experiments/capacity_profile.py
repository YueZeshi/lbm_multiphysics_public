"""Per-depth solid conductivity, capacity and diffusivity on a 3D checkpoint frame.

Role:
    Prints cap_inst = cp_mix*rhos, cap_ref = cp_mix*rhos_ref and cap_1800 = 1800*rhos_ref
    with alpha = k/cap for each book, i.e. the three capacity books the CR experiment
    (design 8.33) can select, and the skin-layer alpha that motivates it
    (audit 5.153.40.1).

Callers:
    operator (acceptance work, audit 5.153); imported by nothing.
"""
import os
import sys

import numpy as np

V_REF, V_SCALE = 250.0, 2050.0
K = {"wood": 0.2046, "intermediate": 0.0936, "char": 0.0936, "moisture": 0.0}
CP = {"wood": 1800.0, "intermediate": 1054.0, "char": 1054.0, "moisture": 0.0}
DX = 1.0e-3
CENTRE = (0.0265, 0.0265, 0.150)
RADIUS = 0.0127
BANDS = [(0.0, 2.5e-4), (2.5e-4, 5e-4), (5e-4, 7.5e-4), (7.5e-4, 1e-3), (1e-3, 1.5e-3),
         (1.5e-3, 2e-3), (2e-3, 3e-3), (3e-3, 6e-3), (6e-3, 9e-3), (9e-3, 12.5e-3)]


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    path = argv[1]
    tag = argv[2] if len(argv) > 2 else os.path.basename(path)
    d = np.load(path, allow_pickle=False)
    solid = np.asarray(d["solid"], dtype=float)
    rhos = np.asarray(d["rhos"], dtype=float)
    rref = np.asarray(d["rhos_ref"], dtype=float) if "rhos_ref" in d.files else np.zeros_like(rhos)
    ts = V_REF + V_SCALE * np.asarray(d["TS_S"], dtype=float)
    nx, ny, nz = solid.shape
    x = (np.arange(nx) + 0.5) * DX
    y = (np.arange(ny) + 0.5) * DX
    z = (np.arange(nz) + 0.5) * DX
    gx, gy, gz = np.meshgrid(x, y, z, indexing="ij")
    r = np.sqrt((gx - CENTRE[0]) ** 2 + (gy - CENTRE[1]) ** 2 + (gz - CENTRE[2]) ** 2)
    depth = RADIUS - r

    mass = np.zeros_like(solid)
    cond = np.zeros_like(solid)
    cp_m = np.zeros_like(solid)
    for name, k in K.items():
        key = "specie_%s_S" % name
        if key not in d.files:
            continue
        s = np.asarray(d[key], dtype=float)
        mass += s
        cond += s * k
        cp_m += s * CP[name]
    live = mass > 1e-9
    cond = np.where(live, cond / np.maximum(mass, 1e-30), 0.0)
    cp_m = np.where(live, cp_m / np.maximum(mass, 1e-30), 0.0)

    print("== %s  (%s)" % (tag, path))
    print("rhos sum %.6e  species mass %.6e  rhos_ref sum %.6e"
          % (rhos.sum(), mass.sum(), rref.sum()))
    hdr = ("%14s %6s %7s %8s %8s %11s %11s %11s %10s %10s %10s %8s"
           % ("band[mm]", "n", "solid", "rhos", "rref", "k", "cap_inst", "cap_ref",
              "a_inst", "a_ref", "a_1800", "T[K]"))
    print(hdr)
    for lo, hi in BANDS:
        m = (depth >= lo) & (depth < hi) & (solid > 0)
        if not m.any():
            continue
        k = cond[m].mean()
        cpi = (cp_m[m] * rhos[m]).mean()
        cpr = (cp_m[m] * rref[m]).mean()
        cpc = (1800.0 * rref[m]).mean()
        print("%6.2f-%-6.2f %6d %7.4f %8.1f %8.1f %11.4f %11.4e %11.4e %10.3e %10.3e %10.3e %8.2f"
              % (lo * 1e3, hi * 1e3, m.sum(), solid[m].mean(), rhos[m].mean(), rref[m].mean(), k,
                 cpi, cpr, k / max(cpi, 1e-30), k / max(cpr, 1e-30), k / max(cpc, 1e-30),
                 ts[m].mean()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
