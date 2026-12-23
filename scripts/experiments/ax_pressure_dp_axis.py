"""Axis-row book dump for the ax pressure arm (report 8.22/8.28 instrument).

The pressure-driven Darcy leg still dies -- after the z-face closure fix (8.27) the
first blow-up moved from the face rows to the AXIS row (i = 0), which points at the
axis-row geometric seed pair (`_source` Theta seed + `axis_geom_seed_readback`) whose
magnitudes are both proportional to the ZERO-ORDER book (Theta) while the first
moment carries rho0*u.  The pair was calibrated at Theta/rho0 ~ 1 (8.19); at
Theta/rho0 = 1925 it is no longer balanced.

This probe prints, for the rows that carry the defect, the three moments of the
stored buffer together with the pieces the kernel's read is made of, so the
mismatch can be named instead of guessed:

    sumG, mr = sum_k e_r G_k, mz = sum_k e_z G_k
    at_static = (1/3)/r_lu,  s = 1/(6 r_lu)
    seed_r    = sum_k e_r seed_k   (the Theta seed the `_source` split branch adds)
    readback  = 0.5*r*at*(Theta - n)      (`axis_geom_seed_readback`, read side adds)
    u0r_R     = mr/(r*n)                   read WITHOUT the readback
    u0r       = (mr + readback)/(r*n)      the kernel's read
    ur        = (u0r + s)*r_lu/(r_lu + tau/3)

Usage:
    PYTHONPATH=src python scripts/experiments/ax_pressure_dp_axis.py [book] [dtheta] [steps]
"""
import sys

import numpy as np

import ax_pressure_dp_book as B

E9 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
               [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=np.float64)
W9 = np.array([4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
               1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0])


def dump(s, n_carrier, tag):
    G = s.G_comp.to_numpy().astype(np.float64)
    r = s.r_field.to_numpy().astype(np.float64)
    th = s.rho.to_numpy().astype(np.float64)
    v = s.v.to_numpy()
    vr = s.v_raw.to_numpy()
    tau = 3.0 * B.NU_LU + 0.5
    for j in (B.NZ // 2, 1):
        for i in (0, 1, 3, B.NR // 2):
            g = G[i, j, :]
            r_lu = r[i] / B.DX
            at = (1.0 / 3.0) / r_lu
            sfold = 1.0 / (6.0 * r_lu)
            sumG = float(g.sum())
            mr = float((g * E9[:, 0]).sum())
            mz = float((g * E9[:, 1]).sum())
            seed = 3.0 * E9[:, 0] * at * (r[i] * W9 * th[i, j])
            seed_r = float(seed.sum())
            readback = 0.5 * r[i] * at * (th[i, j] - n_carrier)
            div = r[i] * n_carrier
            u0r_R = mr / div
            u0r = (mr + readback) / div
            ur = (u0r + sfold) * r_lu / (r_lu + tau / 3.0)
            print("%s i=%d j=%d r=%.6g th=%.9g sumG_over_rth=%.9f "
                  "mr_over_rn=%.6e mz_over_rn=%.6e seed_r_over_rn=%.6e "
                  "readback_over_rn=%.6e u0r_noRB=%.6e u0r=%.6e ur=%.6e "
                  "uR=%.6e vr=%.6e vr_raw=%.6e"
                  % (tag, i, j, r[i], th[i, j], sumG / (r[i] * th[i, j]),
                     mr / div, mz / div, seed_r / div, readback / div,
                     u0r_R, u0r, ur, v[i, j, 1], v[i, j, 0], vr[i, j, 0]))


def main(argv):
    book = argv[1] if len(argv) > 1 else "gauge"
    dtheta = float(argv[2]) if len(argv) > 2 else 1925.0
    steps = int(argv[3]) if len(argv) > 3 else 3
    s, n_carrier, lo, hi = B.solver(book, dtheta)
    print("AXISCONST book=%s n=%.9g theta_lo=%.9g theta_hi=%.9g dx=%.6g nu=%.6g dc=%.6g"
          % (book, n_carrier, lo, hi, B.DX, B.NU_LU, B.DC))
    for k in range(steps + 1):
        dump(s, n_carrier, "AXIS k=%d" % k)
        if k == steps:
            break
        s.step()


if __name__ == "__main__":
    main(sys.argv)
