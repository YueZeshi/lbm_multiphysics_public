"""A/B the second-order NEE wall at the vv2d suite working points.

poiseuille: H=19, nu=0.0375, fx=1e-4, 10k steps, BGK+MRT —
    first-order vs second-order wall, with the three-way decomposition
    (node max / fitted vertex / curvature / uniform offset C).
cavity: 101^2, Re=100, 1e5 steps — Ghia centerline agreement, first vs
    second order.

Usage:
    .venv/Scripts/python.exe scripts/experiments/2d_vv_wall_ab.py poi
    .venv/Scripts/python.exe scripts/experiments/2d_vv_wall_ab.py cavity
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "vv2d"))

import numpy as np  # noqa: E402
import run_vv_suite as vv  # noqa: E402
from run_vv_suite import GHIA_RE100  # noqa: E402


def poi_run(cm_name, second_order, nu=0.0375, fx=1e-4, steps=10000, nx=40, ny=20):
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL

    cm = COLLISION_MODEL.MRT if cm_name == "mrt" else COLLISION_MODEL.BGK
    s = vv._new_solver(f"ab_poi_{cm_name}_{second_order}", nx, ny, cm=cm)
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(nu)
    if cm_name == "mrt":
        s.setup_mrt_rates(s_magic=1.0)
    if second_order:
        s.set_nee_wall_second_order(True)
    s.ext_f[None] = [fx, 0.0, 0.0]
    s.init_simulation()
    for _ in range(steps):
        s.step()
    prof = s.v.to_numpy()[nx // 2, :, 0, 0]
    y = np.arange(ny, dtype=np.float64)
    H = ny - 1
    m = (y > 0) & (y < H)
    M = np.vstack([y[m] * (H - y[m]), np.ones(int(m.sum()))]).T
    (A, C), *_ = np.linalg.lstsq(M, prof[m], rcond=None)
    A_th = fx / (2.0 * nu)
    umax_th = fx * H * H / (8.0 * nu)
    node_err = (prof.max() - umax_th) / umax_th * 100.0
    vert_err = ((A * H * H / 4.0 + C) - umax_th) / umax_th * 100.0
    curv_err = (A / A_th - 1.0) * 100.0
    vv._init_taichi()
    return node_err, vert_err, curv_err, C / umax_th * 100.0


def poi():
    print("case=poiseuille H=19 nu=0.0375 fx=1e-4 (10k steps)")
    print(
        f"{'wall':<14}{'cm':<5}{'node_err%':>11}{'vertex_err%':>13}{'curv_err%':>11}{'C%umax':>9}"
    )
    for second in (False, True):
        for cm in ("bgk", "mrt"):
            ne, ve, ce, co = poi_run(cm, second)
            tag = "1st-order" if not second else "2nd-order"
            print(f"{tag:<14}{cm:<5}{ne:>11.4f}{ve:>13.4f}{ce:>11.4f}{co:>9.3f}")


def cavity_run(second_order, n=101, u_lid=0.1, steps=100000):
    from LBM.util.flag import BC_FLOW

    nu = u_lid * n / 100.0
    s = vv._new_solver("ab_cav_ab", n, n)
    s.visco[None] = nu
    s.init_python()
    for b in range(4):
        s.set_BC(b, BC_FLOW.wall)
    s.set_v_BC_value(3, [u_lid, 0.0, 0.0])
    if second_order:
        s.set_nee_wall_second_order(True)
    s.init_kernel()
    for _ in range(steps):
        s.step()
    ux = s.v.to_numpy()[:, :, 0, 0]
    prof = ux[n // 2, :] / u_lid
    ys = (np.arange(n) + 0.5) / n
    gy = np.array([p[0] for p in GHIA_RE100])
    gu = np.array([p[1] for p in GHIA_RE100])
    interp = np.interp(gy, ys, prof)
    err = np.abs(interp - gu)
    vv._init_taichi()
    return float(err.max()), float(err.mean()), float(prof.min())


def cavity():
    print("case=cavity 101^2 Re=100 1e5 steps (Ghia 1982)")
    print(f"{'wall':<14}{'max|du|':>10}{'mean|du|':>10}{'u_min':>10}")
    for second in (False, True):
        mx, mn, umin = cavity_run(second)
        tag = "1st-order" if not second else "2nd-order"
        print(f"{tag:<14}{mx:>10.4f}{mn:>10.4f}{umin:>10.4f}")


if __name__ == "__main__":
    {"poi": poi, "cavity": cavity}[sys.argv[1]]()
