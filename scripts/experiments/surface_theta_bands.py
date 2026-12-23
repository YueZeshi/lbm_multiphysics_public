"""Surface temperature versus latitude at a fixed depth.

Role:
    Bins the surface layer (0 <= depth < 0.75 mm, solid > 0) by cos(theta) to separate
    a genuine pole/equator gradient from an isolated bad cell, which is what made the
    pole CSV probe read 23.6 K low on the g1deep arm (audit 5.153.41.3).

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
    dx_ = gx - CENTRE[0]
    dy_ = gy - CENTRE[1]
    dz_ = gz - CENTRE[2]
    r = np.sqrt(dx_ ** 2 + dy_ ** 2 + dz_ ** 2)
    depth = RADIUS - r
    cos_t = np.abs(dz_) / np.maximum(r, 1e-12)   # 0 = equatorial, 1 = pole
    live = solid > 0.0
    print("== %s" % tag)
    print("cells live=%d  depth<0.75 mm=%d" % (live.sum(), ((depth >= 0) & (depth < 0.75e-3) & live).sum()))
    print("%12s %6s %8s %8s %8s %8s" % ("cos(theta)", "n", "T_mean", "T_min", "T_max", "solid"))
    for lo, hi in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
        m = live & (depth >= 0.0) & (depth < 0.75e-3) & (cos_t >= lo) & (cos_t < hi)
        if not m.any():
            print("%5.1f-%5.1f    (empty)" % (lo, hi))
            continue
        print("%5.1f-%5.1f %6d %8.2f %8.2f %8.2f %8.4f"
              % (lo, hi, m.sum(), ts[m].mean(), ts[m].min(), ts[m].max(), solid[m].mean()))
    # the two probe cells for reference
    k = int(round(CENTRE[2] / DX - 0.5))
    i = int(round(CENTRE[0] / DX - 0.5))
    j = int(round(CENTRE[1] / DX - 0.5))
    print("centre cell T %.2f" % ts[i, j, k])
    # CSV pole probe -> cell
    iz = int(round(0.1615 / DX))
    ix = int(round(0.0265 / DX))
    iy = int(round(0.0265 / DX))
    print("CSV pole cell (ix,iy,iz)=(%d,%d,%d) T %.2f solid %.4f depth %.3f mm"
          % (ix, iy, iz, ts[ix, iy, iz], solid[ix, iy, iz], (RADIUS - r[ix, iy, iz]) * 1e3))
    # nearest solid cell at 12.2 mm in the equatorial plane (cb_judge point)
    want = 0.0122
    best = None
    for a in range(nx):
        for b in range(ny):
            if solid[a, b, k] <= 0.0:
                continue
            dist = np.hypot(x[a] - CENTRE[0], y[b] - CENTRE[1])
            if best is None or abs(dist - want) < best[0]:
                best = (abs(dist - want), a, b)
    a, b = best[1], best[2]
    print("cb_judge point cell (i,j)=(%d,%d) r=%.2f mm T %.2f solid %.4f depth %.3f mm"
          % (a, b, np.hypot(x[a] - CENTRE[0], y[b] - CENTRE[1]) * 1e3,
             ts[a, b, k], solid[a, b, k], (RADIUS - r[a, b, k]) * 1e3))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
