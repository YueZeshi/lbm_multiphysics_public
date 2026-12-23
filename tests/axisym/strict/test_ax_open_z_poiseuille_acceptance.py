"""Open-z strict AX Poiseuille acceptance for the pressure outlet.

Checks the settled interior profile, axisymmetric macro-flux invariance and
that the final pressure-outlet row does not reverse in a clean straight duct.
"""
import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def test_open_pressure_outlet_recovers_developed_poiseuille_duct():
    """The open-boundary duct must be parabolic away from inlet/outlet layers."""
    ti.init(arch=ti.cpu, offline_cache=True)
    nr, nz, nu, u_in, steps = 9, 64, 0.03, 0.01, 12000
    solver = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                              streaming_model=STREAMING_MODEL.AB,
                              collision_model=COLLISION_MODEL.BGK)
    solver.eos = 1
    solver.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet_pressure]
    solver.set_v_BC_value(2, [0.0, u_in, 0.0])
    solver.set_rho_BC_value(2, 1.0)
    solver.set_rho_BC_value(3, 1.0)
    solver.visco = nu
    solver.rho.fill(1.0)
    solver.v.fill(0.0)
    solver.v_raw.fill(0.0)
    solver.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    solver.flow.init_flow_strict()
    solver.set_time_lattice(1.0)
    for _ in range(steps):
        solver.step()

    rho = solver.rho.to_numpy().astype(np.float64)
    uz = solver.v.to_numpy().astype(np.float64)[:, :, 1]
    r = np.arange(nr, dtype=np.float64) + 0.5
    ring = 2.0 * np.pi * r
    flux = (ring[:, None] * rho * uz).sum(axis=0)

    # The inlet/outlet development layers are excluded. The cylindrical
    # Hagen–Poiseuille solution is affine in -r^2 at these mature cross-sections.
    fits = []
    for j in (24, 32, 40, 48):
        design = np.column_stack((np.ones(nr), -(r * r)))
        coeff, *_ = np.linalg.lstsq(design, uz[:, j], rcond=None)
        predicted = design @ coeff
        ss_tot = float(np.sum((uz[:, j] - uz[:, j].mean()) ** 2))
        r2 = 1.0 - float(np.sum((uz[:, j] - predicted) ** 2)) / ss_tot
        fits.append(r2)
        assert coeff[1] > 0.0, f"j={j}: profile curvature is not Poiseuille-like"
    assert min(fits) >= 0.9998, f"developed open-duct profile R² {fits}"

    interior_flux = flux[8:nz - 2]
    span = float((interior_flux.max() - interior_flux.min()) / interior_flux.mean())
    assert span < 0.001, f"interior annular macro-flux span {span:.4%}"
    assert float(uz[:, -1].min()) > 0.0, (
        f"clean pressure-outlet row has reverse axial flow: min={uz[:, -1].min():.6g}")
    assert np.isfinite(uz).all() and np.isfinite(rho).all()
