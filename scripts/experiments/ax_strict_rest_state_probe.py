"""ax strict: measure the THIRD leg of the rest-state cancellation chain.

WHY THIS EXISTS
---------------
`` section 12 established by knock-out that
the uniform rest state's residual (`u_r ~ 1e-10 * (nu/0.4)^2` at the axis) is the
leftover of a THREE-WAY near-cancellation between

  (i)  the forward seed `+1/(6 r_lu)` in `_macro_local`,
  (ii) the source's geometric term `(1/3)/r_lu` in `_source`, and
  (iii) the transformed state the INITIALISER writes.

(i) and (ii) have been knocked out; (iii) has not been measured.  A clean
`-0.25` fell out of the (i)+(ii) knock-out, whereas the `_flow.py:1397` inverse
map would predict `-1/(6 r_lu) = -1/3`, so the initialiser is known NOT to be
that BC-path inverse -- but what it actually writes was never read.

WHAT THIS MEASURES
------------------
For a uniform rest state (rho = 1, u = 0, no force), at the axis row and its
neighbours:

  * the transformed radial velocity `u0r = sum_k e9[k][0]*G[k] / (r*rho)` that the
    initialiser's populations imply, BEFORE any step;
  * the same quantity after ONE step, next to the physical `u_r` the solver
    stores -- so the forward map's input and output are both visible;
  * the seed's own contribution `1/(6 r_lu)` and the seed's value after the map,
    `1/(6 (r_lu + nu))`, for direct comparison.

ASCII-only prints (the Windows console is GBK).
"""
from __future__ import annotations

import argparse
import pathlib
import sys


def _find_root() -> pathlib.Path:
    here = pathlib.Path(__file__).resolve()
    for cand in [here.parent, *here.parents]:
        if (cand / "pyproject.toml").is_file():
            return cand
    raise RuntimeError("repo root not found above %s" % here)


ROOT = _find_root()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

# D2Q9 order used by the ax kernels (see _flow.py's own banner).
E9 = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1),
               (1, 1), (-1, 1), (-1, -1), (1, -1)], dtype=float)


def _read_G(s):
    g = s.G_comp.to_numpy()
    g = np.asarray(g)
    if g.ndim == 4:          # (nr, nz, 1, 9)
        g = g[:, :, 0, :]
    return g


def _transformed_ur(s, i, j):
    """u0r = sum_k e9[k][0]*G[k] / (r*rho), the forward map's radial input."""
    g = _read_G(s)[i, j]
    r = float(s.r_field[i]) / s.dx if hasattr(s, "r_field") else i + 0.5
    rho = float(np.sum(g)) / r
    return float(np.dot(E9[:, 0], g)) / (r * rho), rho


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nu", type=float, default=0.2)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--fp", default="64", choices=["32", "64"],
                    help="run in f32 or f64: a drift that is round-off scales "
                         "with the format, a discretisation effect does not")
    args = ap.parse_args()

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False,
            default_fp=(ti.f64 if args.fp == "64" else ti.f32))
    n, nu = args.n, args.nu
    s = LBM2DAxialSolver(Lx=float(n - 1), Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = nu
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)

    print("nu=%r  n=%d  fp=%s   (uniform rest state, no force)"
          % (nu, n, args.fp))
    print("%-4s %-10s %-22s %-22s %-14s"
          % ("i", "r_lu", "u0r before step", "u0r after 1 step",
             "u_r stored"))
    before = {i: _transformed_ur(s, i, 0)[0] for i in range(n)}
    s.step()
    for i in range(min(6, n)):
        u0r_after, rho = _transformed_ur(s, i, 0)
        r_lu = (float(s.r_field[i]) / s.dx) if hasattr(s, "r_field") else i + 0.5
        print("%-4d %-10.4f %-22.12e %-22.12e %-14.6e"
              % (i, r_lu, before[i], u0r_after,
                 float(s.v_raw.to_numpy()[i, 0, 0])))
    print()
    print("seed reference:  1/(6 r_lu)            at the axis = %.10f" % (1.0 / 3.0))
    print("                 after the forward map 1/(6(r_lu+nu)) = %.10f"
          % (1.0 / (6.0 * (0.5 + nu))))
    print("section-12 (i)+(ii) knock-out implied u0r = -0.25 exactly")
    print("_flow.py:1397 inverse map would give    u0r = -1/(6 r_lu) = %.10f"
          % (-1.0 / 3.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
