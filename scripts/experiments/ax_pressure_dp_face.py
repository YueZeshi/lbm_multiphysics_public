"""Per-row Theta / u_z dump of the pressure-driven Darcy leg at steady state.

Hypothesis under test ( round 2): in the SPLIT arm the z-face closure
computes the face velocity from the MASS book deficit

    u_face = C1 / (r * Theta_bc),   C1 = r*Theta_bc - A - 2B,

which is the exact discrete mass balance of the DENSITY arm.  But in the split
arm the zeroth moment is the PRESSURE potential Theta = p_LU/cs^2, not a mass, so
that identity turns a *pressure* deficit into a velocity:

    u_face = (Theta_bc - Theta_interior) / Theta_bc = -dTheta/dz / Theta   (per cell)

This script prints, row by row, Theta and u_z at both faces plus the bulk, so the
identity can be checked against the measured face velocity.

Usage: PYTHONPATH=src python scripts/experiments/ax_pressure_dp_face.py [book] [dtheta] [steps] [every]
"""
import sys

import numpy as np

import ax_pressure_dp_book as B


def dump(s, book, dtheta, step):
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    th = rho[B.NR // 2, :]
    uz = v[B.NR // 2, :, 1]
    print("FACE book=%s step=%d th_min=%.8g th_max=%.8g dth=%.8g" %
          (book, step, th.min(), th.max(), th[0] - th[-1]))
    print("FACEROW " + " ".join("%d:%.6g" % (j, th[j]) for j in range(B.NZ)))
    print("FACEUZ " + " ".join("%d:%.4g" % (j, uz[j]) for j in range(B.NZ)))
    # the two candidate face-velocity books
    for tag, jb, ji in (("j0", 0, 1), ("jN", B.NZ - 1, B.NZ - 2)):
        pred = (th[jb] - th[ji]) / th[jb]
        print("FACECHECK %s book=%s step=%d u_meas=%.6g u_massbook=%.6g "
              "ratio=%.6g dth_over_theta=%.6g"
              % (tag, book, step, uz[jb], uz[jb],
                 (uz[jb] / pred) if pred else float("nan"), pred))


def run(book="gauge", dtheta=1925.0, steps=200, every=50):
    s, n_carrier, theta_lo, theta_hi = B.solver(book, dtheta)
    print("FACECONST book=%s n=%.6g dtheta=%.6g theta_lo=%.6g theta_hi=%.6g"
          % (book, n_carrier, dtheta, theta_lo, theta_hi))
    dump(s, book, dtheta, 0)
    for k in range(steps):
        s.step()
        if (k + 1) % every == 0 or k == 0:
            dump(s, book, dtheta, k + 1)
        if not np.isfinite(s.rho.to_numpy()).all():
            print("FACENAN book=%s at step %d" % (book, k + 1))
            break


if __name__ == "__main__":
    run(book=sys.argv[1] if len(sys.argv) > 1 else "gauge",
        dtheta=float(sys.argv[2]) if len(sys.argv) > 2 else 1925.0,
        steps=int(sys.argv[3]) if len(sys.argv) > 3 else 200,
        every=int(sys.argv[4]) if len(sys.argv) > 4 else 50)
