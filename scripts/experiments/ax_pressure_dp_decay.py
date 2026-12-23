"""Decay test for the ax pressure carrier: is the porous drag applied at all?

The report's 8.25 finding is that the pressure-driven Darcy leg's steady velocity
is beta-INDEPENDENT (beta = 6414/16035/25657 all give u = 1.44e-6), which is not
what `u = cs^2 grad(Theta)/(n beta)` predicts.  Two readings are possible:

  (A) the pressure drive is much larger than `cs^2 grad(Theta)/n`, or
  (B) the drag book does not remove momentum at the encoded rate beta.

This probe separates them with a zero pressure gradient (dtheta = 0, uniform
Theta = Theta_bc, so the drive is exactly zero) and a uniform initial axial
velocity U0.  The drag must then kill U0 within ONE step when beta*dt >> 1:

    u(1) = U0 * exp(-beta)          (exact integrator, darcy-high lane)

so for beta = 6414 the read after step 1 is U0*e^-6414 ~ 0.  If instead u decays
at a rate ~O(1) per step - and the decay rate does not move when beta is scaled
by 10x / 100x - the drag book is inert in the split arm.

The same run at beta -> 0 is the control: with no drag and no pressure drive the
only sink is the face closure (which forces u_face from the mass book), so a
slow inward decay is expected there and is NOT evidence of a defect.

Usage:
    PYTHONPATH=src python scripts/experiments/ax_pressure_dp_decay.py [book] [dtheta] [u0] [steps]
    BOOK_DC=<physical 1/m^2>  scales beta (beta = eps * nu_lu * DC * dx^2).
"""
import os
import sys

import numpy as np

import ax_pressure_dp_book as B


def _u_read(s):
    """Interior bulk axial velocity of the mid radial row + face values."""
    v = s.v.to_numpy()
    uz = v[B.NR // 2, :, 1]
    return float(np.mean(uz[2:-2])), float(uz[0]), float(uz[B.NZ - 1]), uz


def run(book="gauge", dtheta=0.0, u0=1.0e-3, steps=12):
    s, n_carrier, theta_lo, theta_hi = B.solver(book, dtheta)
    beta = float(os.environ.get("BOOK_DC", B.DC)) * B.POROSITY * B.NU_LU * B.DX * B.DX
    # Rebuild the stored distributions around a uniform axial velocity U0: the
    # init kernel reads v_raw, so this is the momentum book we start from.
    uv = np.zeros((B.NR, B.NZ, 3), dtype=np.float64)
    uv[:, :, 1] = u0
    s.v.from_numpy(uv)
    s.v_raw.from_numpy(uv)
    s.flow.init_flow_strict()
    mean, uf0, ufl, uz = _u_read(s)
    print("DECAYCONST book=%s n=%.6g beta=%.6g nu_lu=%.6g dc=%.6g u0=%.6g "
          "npred_step1=%.6g" % (book, n_carrier, beta, B.NU_LU,
                                float(os.environ.get("BOOK_DC", B.DC)),
                                u0, u0 * np.exp(-beta)))
    print("DECAYSTEP book=%s step=0 u_mean=%.6g u_face0=%.6g u_faceN=%.6g head=%.6g mid=%.6g tail=%.6g"
          % (book, mean, uf0, ufl, uz[2], uz[B.NZ // 2], uz[B.NZ - 3]))
    hist = [mean]
    for k in range(steps):
        s.step()
        th = s.rho.to_numpy()
        mean, uf0, ufl, uz = _u_read(s)
        hist.append(mean)
        print("DECAYSTEP book=%s step=%d u_mean=%.6g u_face0=%.6g u_faceN=%.6g "
              "head=%.6g mid=%.6g tail=%.6g th=[%.6g,%.6g] fin=%s"
              % (book, k + 1, mean, uf0, ufl, uz[2], uz[B.NZ // 2],
                 uz[B.NZ - 3], th.min(), th.max(),
                 bool(np.isfinite(th).all() and np.isfinite(uz).all())))
        if not (np.isfinite(hist[-1]) and np.isfinite(th).all()):
            break
    # log-decay slope over the steps where u is still resolvable
    h = np.array(hist, dtype=np.float64)
    ok = np.where(np.abs(h) > 1e-12)[0]
    if ok.size >= 2:
        a, b = ok[0], ok[-1]
        slope = (np.log(abs(h[b])) - np.log(abs(h[a]))) / (b - a)
        print("DECAYSLOPE book=%s slope=%.6g per_step decay=%.6g beta=%.6g ratio=%.6g"
              % (book, slope, -slope, beta, (beta / max(-slope, 1e-30))))
    print("DECAYSUMMARY book=%s beta=%.6g u0=%.6g u_after1=%.6g u_last=%.6g finite=%s"
          % (book, beta, u0, hist[1] if len(hist) > 1 else float("nan"),
             hist[-1], bool(np.isfinite(hist[-1]))))


if __name__ == "__main__":
    run(book=sys.argv[1] if len(sys.argv) > 1 else "gauge",
        dtheta=float(sys.argv[2]) if len(sys.argv) > 2 else 0.0,
        u0=float(sys.argv[3]) if len(sys.argv) > 3 else 1.0e-3,
        steps=int(sys.argv[4]) if len(sys.argv) > 4 else 12)
