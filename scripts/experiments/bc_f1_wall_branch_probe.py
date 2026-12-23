"""Audit finding F1, part 1: does the 3D AB NEE wall leak/gain mass that 2D does not?

Code fact (read, not inferred): ``LBM3D/_bchandler.py::apply_NEE_flow_face_AB``
has no ``bc_is_wall`` parameter at all. Its density-BC section applies
``bc_is_zero_grad_rho`` unconditionally -- and the wall preset IS zeroGradient
rho -- then reconstructs all 19 directions identically for wall / inlet / outlet.

2D's ``apply_NEE_flow_face_AB`` has the wall branch, the ``not bc_is_wall``
exclusion on the density BC, and the ``wall_rho_relax`` renormalisation. Its
docstring records why: the zeroGradient rho macro stomped ``rho[wall] =
rho[nbr]`` BEFORE the NEE reconstruction read it, so ``feq_b`` was evaluated at
the neighbour's density and the wall row lost its own density memory each step
-- a deterministic global mass leak, showing up as a linear <rho> drift.

This probe runs the SAME dimensionless Poiseuille working point in 2D and 3D and
reports per format:

  * <rho> at a series of checkpoints  -- the mass-inventory signature
  * u_max against F*H^2/(8 nu)        -- the visible consequence

Wall-normal direction is y in both formats; the profile is averaged over every
other axis (the periodicity direction and, for 3D, z). addendum -- three false readings were taken from this same profile
before it was right, and each one still looked like a result:

(a) The interval must not start at step 0. Step 0 precedes any collision here,
    so rho(0) is the un-relaxed BC deterministic value, not the initial datum
    from which <rho> evolves; a 0-based fit reads this linear ramp as ~5x
    super-linear growth. Hence CHECKPOINTS starts at 500.
(b) Comparing an early window's drift rate against a late window's does NOT
    measure convexity when the total step count is fixed: the two windows are
    the two halves of one fit, so their rates differ only by sampling noise.
    Fit the exponent over several retained checkpoints instead.
(c) A single-line wall-normal slice must never be reintroduced here. The 3D v
    field is laid out (NX, NY, NZ), so ``v[NX//2, :, NZ//2]`` walks along x at
    one y and returns boundary rows, not a wall-normal profile; an earlier
    version of this file did exactly that and reported a "profile" whose two
    ends were both walls. Use mean over the other axes, as done here.
"""
from __future__ import annotations

import sys

import numpy as np
import taichi as ti

sys.path.insert(0, "src")

from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NU_LU = 0.1          # tau = 3*nu + 0.5 = 0.8, omega = 1.25
FX_LU = 1e-4         # ext_f is read raw, in lattice units
NX, NY, NZ = 20, 16, 12
H_CELLS = NY - 1     # on-grid walls: no-slip at the first and last node
U_MAX_THEORY = FX_LU * H_CELLS**2 / (8.0 * NU_LU)   # = 0.028125
DX, DT = 2.0e-4, 5.0e-5
STEPS = 8000
CHECKPOINTS = (500, 1000, 2000, 4000, 8000)


def _run(s, steps, ux_of):
    """March the solver, sampling <rho>; return (history, wall-normal profile)."""
    hist = []
    for n in range(1, steps + 1):
        s.step()
        if n in CHECKPOINTS:
            r = s.rho.to_numpy()
            hist.append((n, float(np.mean(r)), float(np.min(r)), float(np.max(r))))
    ux = ux_of(s)                      # (NX, NY[, NZ]) streamwise component
    others = tuple(a for a in range(ux.ndim) if a != 1)   # average all but y
    prof = ux.mean(axis=others)
    return hist, np.asarray(prof, dtype=np.float64)


def run_2d(steps: int = STEPS):
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM2DSolver(NX * DX, NY * DX, 1.0, DX, DT, "f1_2d",
                    False, False, False, False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    for face, bc in ((0, BC_FLOW.periodic), (1, BC_FLOW.periodic),
                     (2, BC_FLOW.wall), (3, BC_FLOW.wall)):
        s.set_BC(face, bc)
    s.set_viscosity(NU_LU * DX * DX / DT)
    s.ext_f[None] = ti.Vector([FX_LU, 0.0, 0.0])
    s.init_simulation()
    return _run(s, steps, lambda slv: slv.v.to_numpy()[..., 0, 0])


def run_3d(steps: int = STEPS):
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM3DSolver(NX * DX, NY * DX, NZ * DX, DX, DT, "f1_3d",
                    isThermal=False, isChemical=False,
                    collision_model=COLLISION_MODEL.BGK,
                    streaming_model=STREAMING_MODEL.AB)
    for face, bc in ((0, BC_FLOW.periodic), (1, BC_FLOW.periodic),
                     (2, BC_FLOW.wall), (3, BC_FLOW.wall),
                     (4, BC_FLOW.periodic), (5, BC_FLOW.periodic)):
        s.set_BC(face, bc)
    s.set_viscosity(NU_LU * DX * DX / DT)
    s.ext_f[None] = ti.Vector([FX_LU, 0.0, 0.0])
    s.init_simulation()
    return _run(s, steps, lambda slv: slv.v.to_numpy()[..., 0])


def report(tag, hist, prof):
    print()
    print("--- %s ---" % tag)
    print("%-8s %-16s %-16s %-16s" % ("step", "<rho>", "rho_min", "rho_max"))
    for n, mean, lo, hi in hist:
        print("%-8d %-16.12f %-16.12f %-16.12f" % (n, mean, lo, hi))
    first, last = hist[0][1], hist[-1][1]
    dn = hist[-1][0] - hist[0][0]
    drift = (last - first) / dn if dn else float("nan")
    print("  <rho> %+.6e -> %+.6e over %d steps  (drift/step = %+.3e)"
          % (first - 1.0, last - 1.0, dn, drift))
    u_max = float(np.max(np.abs(prof)))
    err = (u_max - U_MAX_THEORY) / U_MAX_THEORY
    print("  u_max = %.8f LU vs theory %.8f  (%+.3f%%)"
          % (u_max, U_MAX_THEORY, err * 100.0))
    print("  wall cells: u[0]=%+.3e  u[-1]=%+.3e  (rel to u_max: %.2e / %.2e)"
          % (prof[0], prof[-1], abs(prof[0]) / u_max, abs(prof[-1]) / u_max))
    return drift, err


if __name__ == "__main__":
    print("=== F1: 3D AB NEE has no wall branch (2D has the fix) ===")
    print("working point: nu_lu=%g  F_lu=%g  NY=%d (H=%d)  NX=%d  NZ=%d"
          % (NU_LU, FX_LU, NY, H_CELLS, NX, NZ))
    print("u_max theory  = F*H^2/(8 nu) = %.8f LU" % U_MAX_THEORY)
    print("AB streaming, BGK, f64, %d steps" % STEPS)

    d2, e2 = report("2D (apply_NEE_flow_face_AB WITH wall branch)", *run_2d())
    d3, e3 = report("3D (apply_NEE_flow_face_AB, NO wall branch)", *run_3d())

    print()
    print("=== verdict ===")
    print("  drift/step:  2D %+.3e   3D %+.3e" % (d2, d3))
    print("  amplitude:   2D %+.3f%%   3D %+.3f%%" % (e2 * 100, e3 * 100))
    print("  |3D drift| / |2D drift| = %.3g" % (abs(d3 / d2) if d2 else float("inf")))
    if abs(d3) > 10 * abs(d2) and abs(d3) > 1e-10:
        print("  F1 LIVE: 3D drifts at a rate 2D does not.")
    else:
        print("  F1 NOT REPRODUCED at this working point.")
