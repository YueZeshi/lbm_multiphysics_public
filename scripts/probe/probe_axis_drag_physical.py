"""Axis-row physical drag experiment: does removing the seed-polarized
radial velocity from the porous drag lift the dc-proportional axis deficit?

Matrix: dc in {0, 0.3, 1.0} x axis_drag_physical {OFF, ON}, wall projection
ON for dc>0. Targets: rho_ax -> 1.0 with the hook ON; dc=0 untouched;
sumH conserved; Darcy terminal preserved.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=True)

import numpy as np  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

EPS_PORO, NU, A = 0.75, 0.2, 2e-5
STEPS = 8000


def channel(dc, drag_physical):
    s = LBM2DAxialSolver(Lx=float(15), Ly=float(16), nz=16, dx=1.0, dt=1.0,
                         isPoro=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = NU
    s.ext_f[None] = ti.Vector([0.0, A, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.solid.fill(1.0 - EPS_PORO)
    s.coefDarcy.fill(dc)
    s.coefForchheimer.fill(0.0)
    # 归档轴行读数打在代数隐式解上（当前缺省即它）；本探针仍显式摘掉时间积分腿，
    # 一使 `axisDragPhysical` 的可组合性不随缺省变动漂移，二使 OFF/ON 两条腿
    # 的唯一自变量是 `axisDragPhysical` 本身。
    s.set_drag_exact_integrator(False)
    if dc > 0.0:
        s.set_wall_mass_projection(True)
    if drag_physical:
        s.set_axis_drag_physical(True)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def run(dc, drag_physical):
    s = channel(dc, drag_physical)
    base = None
    for k in range(1, STEPS + 1):
        s.step()
        if k == 1:
            base = float(s.G_comp.to_numpy().sum())
    sumH = float(s.G_comp.to_numpy().sum())
    G = s.G_comp.to_numpy()
    r = np.arange(G.shape[0]) + 0.5
    rho = G.sum(axis=2) / r[:, None]
    u = s.v_raw.to_numpy()
    h0a = float(G[0].sum())
    s.step()
    h0b = float(s.G_comp.to_numpy()[0].sum())
    print(f"dc={dc:<4} drag_phys={int(drag_physical)}: "
          f"sumH drift {sumH / base - 1.0:+.3e}  "
          f"rho_ax {rho[0].mean():.4f}  rho[1] {rho[1].mean():.4f}  "
          f"rho[2] {rho[2].mean():.4f}  rho_mean {rho.mean():.4f}  "
          f"uz_core {u[0, :, 1].mean():.3e}  "
          f"dH0 {h0b - h0a:+.2e}  finite {np.all(np.isfinite(G))}")


if __name__ == "__main__":
    u_term = A / (EPS_PORO * NU)
    print(f"Darcy terminal (dc=1): {u_term:.3e}")
    for dc in (1.0, 0.3, 0.0):
        for dp in (False, True):
            run(dc, dp)
