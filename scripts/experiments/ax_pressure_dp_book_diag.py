"""Per-step death-watch for one eqSplit `pressure` book.

Reuses scripts/experiments/ax_pressure_dp_book.py (same solver, same BCs) but
prints, for the first `steps` steps, the quantities that discriminate the
candidate death mechanisms:

  * min/max Theta and where they sit (zeroth-moment book),
  * min stored population G (negative populations => mass drained to EPS),
  * the mid-row Theta profile (a 1-D incompressible leg must stay uniform),
  * the two halves of the first-moment book on the face rows and the axis rows:
    mr/(r n)  (raw)  vs  (mr+readback)/(r n)  (what `_macro_local` divides),
  * the reconstructed u_r and the published u_z.

Usage:
  PYTHONPATH=src python scripts/experiments/ax_pressure_dp_book_diag.py \
      <book:rel|abs|gauge|cond> <dtheta> <steps> [stride]
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ax_pressure_dp_book as B  # noqa: E402

E = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
              [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=np.float64)
JSHOW = (0, 1, 2, 3, 5, 10, 20, 30, 38, 39, B.NZ - 1)


def diag(s, k, n_carrier):
    G = s.G_comp.to_numpy()
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    r = s.r_field.to_numpy()[:, None]
    m0 = G.sum(axis=2)
    mr = np.einsum("k,ijk->ij", E[:, 0], G)
    at = (1.0 / 3.0) / (r / B.DX)
    readback = 0.5 * r * at * (m0 / r - n_carrier)
    nr = B.NR
    row = rho[nr // 2]
    gmin = float(G.min())
    gmin_axis = float(G[0].min())
    vr = v[:, :, 0]
    uz = v[:, :, 1]
    print("DIAG k=%-4d th=[%.6g,%.6g] argmin=(%d,%d) Gmin=%.3e Gmin_axis=%.3e "
          "vrmax=%.3e vzmax=%.3e vzmid=%.3e fin=%s"
          % (k, rho.min(), rho.max(),
             np.unravel_index(np.argmin(rho), rho.shape)[0],
             np.unravel_index(np.argmin(rho), rho.shape)[1],
             gmin, gmin_axis, np.abs(vr).max(), np.abs(uz).max(),
             float(np.mean(uz[nr // 2, 2:-2])),
             bool(np.isfinite(rho).all() and np.isfinite(G).all())))
    print("DIAG th_mid  " + " ".join("%d:%.6g" % (q, row[q]) for q in JSHOW))
    print("DIAG rawmid  " + " ".join("%d:%.4g" % (q, mr[nr // 2, q] / (r[nr // 2, 0] * n_carrier))
                                     for q in JSHOW))
    print("DIAG readmid " + " ".join("%d:%.4g" % (q, (mr[nr // 2, q] + readback[nr // 2, q])
                                                  / (r[nr // 2, 0] * n_carrier)) for q in JSHOW))
    print("DIAG vr_axis " + " ".join("i%d:j0:%.4g,j20:%.4g" % (i, vr[i, 0], vr[i, 20])
                                     for i in (0, 1, 2, 3, 5)))
    net = (mr + readback) / (r * n_carrier)
    iv = np.unravel_index(np.argmax(np.abs(vr)), vr.shape)
    iu = np.unravel_index(np.argmax(np.abs(uz)), uz.shape)
    ir = np.unravel_index(np.argmax(np.abs(net)), net.shape)
    print("DIAG argmax vr=(%d,%d)%.3e uz=(%d,%d)%.3e read=(%d,%d)%.3e"
          % (iv[0], iv[1], vr[iv], iu[0], iu[1], uz[iu], ir[0], ir[1], net[ir]))


def main():
    book = sys.argv[1] if len(sys.argv) > 1 else "rel"
    dtheta = float(sys.argv[2]) if len(sys.argv) > 2 else 1925.0
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    stride = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    s, n_carrier, theta_lo, theta_hi = B.solver(book, dtheta)
    print("DIAGCONST book=%s n=%.6g th=[%.6g,%.6g] beta=%.4g uz_darcy=%.4g"
          % (book, n_carrier, theta_lo, theta_hi, B.BETA, B.U_LU))
    diag(s, 0, n_carrier)
    for k in range(1, steps + 1):
        s.step()
        if k % stride == 0 or k <= 5:
            diag(s, k, n_carrier)
        if not np.isfinite(s.rho.to_numpy()).all():
            print("DIAGNAN at step %d" % k)
            break


if __name__ == "__main__":
    main()
