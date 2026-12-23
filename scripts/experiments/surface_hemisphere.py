"""Surface layer split by hemisphere (north = dz > 0).

Role:
    Tests whether a cold pocket at the +z pole is a one-sided asymmetry (upstream gas,
    the flow runs along z) or a single outlier cell; g1deep shows +20.57 K, g1 +2.03 K
    (audit 5.153.41.3).

Callers:
    operator (acceptance work, audit 5.153); imported by nothing.
"""
import sys

import numpy as np

V_REF, V_SCALE = 250.0, 2050.0
DX = 1.0e-3
CENTRE = (0.0265, 0.0265, 0.150)
RADIUS = 0.0127


def main(argv):
    path = argv[1]
    tag = argv[2] if len(argv) > 2 else path
    d = np.load(path, allow_pickle=False)
    solid = np.asarray(d["solid"], dtype=float)
    ts = V_REF + V_SCALE * np.asarray(d["TS_S"], dtype=float)
    nx, ny, nz = solid.shape
    x = (np.arange(nx) + 0.5) * DX
    y = (np.arange(ny) + 0.5) * DX
    z = (np.arange(nz) + 0.5) * DX
    gx, gy, gz = np.meshgrid(x, y, z, indexing="ij")
    dz_ = gz - CENTRE[2]
    r = np.sqrt((gx - CENTRE[0]) ** 2 + (gy - CENTRE[1]) ** 2 + dz_ ** 2)
    depth = RADIUS - r
    live = solid > 0.0
    ring = live & (depth >= 0.0) & (depth < 0.75e-3)
    print("== %s" % tag)
    for name, m in (("north dz>0", ring & (dz_ > 0.0)), ("south dz<0", ring & (dz_ < 0.0))):
        print("%12s n=%4d T %.2f (min %.2f max %.2f)" % (name, m.sum(), ts[m].mean(), ts[m].min(), ts[m].max()))
    # the CSV cell and its 6-face neighbours at the same depth band
    ix = iy = int(round(0.0265 / DX))
    iz = int(round(0.1615 / DX))
    print("CSV cell T %.2f" % ts[ix, iy, iz])
    for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        a, b, c = ix + di, iy + dj, iz + dk
        if 0 <= a < nx and 0 <= b < ny and 0 <= c < nz:
            print("  nb (%+d,%+d,%+d) T %.2f solid %.4f depth %+.3f mm"
                  % (di, dj, dk, ts[a, b, c], solid[a, b, c], (RADIUS - r[a, b, c]) * 1e3))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
