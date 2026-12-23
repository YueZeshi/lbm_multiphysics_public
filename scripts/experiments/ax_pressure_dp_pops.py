"""Dump the 9 populations around the z-face rows of the pressure-carrier book.

Role:
    Diagnostic for the ax `eqSplit: pressure` arm: after a few steps of the
    pressure-driven-Darcy geometry, print the stored populations G_k at the
    face rows (j = 0, 1, 2) and at an interior row (j = NZ//2) for the axis
    row (i = 0), a mid row and the outer wall row.  Step 1 already shows
    which population the face closure stamps away from the interior book, so
    the n = O(1) inconsistency can be named instead of inferred.

Callers:
    Manual experiment only (scripts/experiments); no production import.

Usage:
    PYTHONPATH=src python scripts/experiments/ax_pressure_dp_pops.py [book] [dtheta] [steps]
    book = rel|abs|gauge|cond (default abs), dtheta (default 0), steps (default 1)
"""

import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ax_pressure_dp_book as P  # noqa: E402

BOOK = sys.argv[1] if len(sys.argv) > 1 else "abs"
DTHETA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
JCOLS = (0, 1, 2, P.NZ // 2)
ROWS = (0, P.NR // 2, P.NR - 1)


def main():
    os.environ.setdefault("BOOK_IGNORE_GUARD", "1")
    s, n_carrier, theta_lo, theta_hi = P.solver(BOOK, DTHETA)
    lo, hi = theta_lo, theta_hi
    if os.environ.get("BOOK_LINEAR_IC") == "1":
        lo, hi = hi, lo
    print("POPS book=%s n=%.6g theta=[%.6g, %.6g] dtheta=%.6g steps=%d"
          % (BOOK, n_carrier, lo, hi, DTHETA, STEPS))
    r = s.r_field.to_numpy()[:, None]
    for step in range(1, STEPS + 1):
        s.step()
        if step != STEPS and step not in (1, 2):
            continue
        G, rr, m0, mr, mz = P.moments(s)
        rho = s.rho.to_numpy()
        v = s.v.to_numpy()
        print("--- after step %d" % step)
        for i in ROWS:
            for j in JCOLS:
                g = G[i, j]
                print("POPS i=%d j=%d r=%.3f th=%.6g pops=[%s]"
                      % (i, j, r[i, 0], rho[i, j],
                         " ".join("%.6e" % float(x) for x in g)))
                print("  moments m0=%.6e m0/r=%.6e mr=%.6e mr/r=%.6e "
                      "mz=%.6e mz/r=%.6e v=(%.6e %.6e)"
                      % (m0[i, j], m0[i, j] / r[i, 0], mr[i, j],
                         mr[i, j] / r[i, 0], mz[i, j], mz[i, j] / r[i, 0],
                         v[i, j, 0], v[i, j, 1]))
        # interior-to-face differences (the closure's imprint)
        for i in ROWS:
            base = G[i, P.NZ // 2]
            for j in (0, 1):
                d = (G[i, j] - base)
                print("DIFF i=%d j=%d pops=[%s]" % (i, j,
                      " ".join("%+.3e" % float(x) for x in d)))
    print("POPS done")


if __name__ == "__main__":
    main()
