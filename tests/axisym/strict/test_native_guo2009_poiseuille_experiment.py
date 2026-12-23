"""Poiseuille convergence experiment with paper wall NEES path."""

import numpy as np
from native_guo2009_axisym import initialize, macro_ghat, step
from native_guo2009_convergence import (
    observed_order,
    poiseuille_exact,
    weighted_relative_l2,
)


def run_case(nr, tau, steps=None, wall_source_radius_mode="ghost", wall_source_approximation=True):
    # Keep physical R=1 and dx=R/nr; the native reference is normalized in LU.
    nz = 4
    if steps is None:
        steps = 12 * nr * nr
    dx = 1.0 / nr
    rt = 1.0 / 3.0
    ax = 2.0e-7 * dx * dx
    r, g = initialize(nr, nz, tau=tau, acceleration=(0.0, ax))
    for _ in range(steps):
        g = step(g, r, tau=tau, acceleration=(0.0, ax), wall_nees=True,
                  wall_radius=1.0 / dx,
                  wall_source_radius_mode=wall_source_radius_mode,
                  wall_source_approximation=wall_source_approximation, rt=rt)
    _, u = macro_ghat(g, r, tau=tau, acceleration=(0.0, ax))
    ux = u[:, :, 1].mean(axis=1)
    # Native lattice radii are already in lattice units; compare with the
    # physical wall radius R=nr in the same lattice-unit coordinate system.
    exact = poiseuille_exact(r, 1.0 / dx, ax, tau, rt=rt)
    return weighted_relative_l2(ux, exact, r), r, ux, exact


def test_three_grid_poiseuille_reports_errors_and_order():
    vals = [run_case(n, 0.75) for n in (8, 12, 16)]
    errors = [v[0] for v in vals]
    order = observed_order(errors, [8, 12, 16])
    print("Poiseuille errors", errors, "order", order)
    # 与 test_native_guo2009_poiseuille_convergence 同门槛：旧写法只断言
    # errors[-1] < 2.0（= 相对 L2 误差 200 %，恒真；实测 0.0089）且 order 只打印。
    assert np.isfinite(errors).all()
    assert errors[2] < errors[1] < errors[0]
    assert order > 1.9, f"observed order {order:.3f} (want > 1.9)"
    assert errors[-1] < 0.02, f"finest-grid relative L2 {errors[-1]:.4f} (want < 0.02)"
