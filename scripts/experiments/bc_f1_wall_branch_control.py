"""Audit finding F1, part 2: controls that separate correlation from cause.

``bc_f1_wall_branch_probe.py`` measured, at one shared dimensionless point:

    2D (wall branch present)   drift/step = -5.7e-17   (flat)
    3D (wall branch absent)    drift/step = +3.6e-06   (grows 2.8% in 8000 steps)

That is a correlation. Three controls decide whether the missing wall branch is
the cause:

  A. 3D, NEE walls      -- the drift leg (re-measured here)
  B. 3D, NEBB walls     -- THE valid control: identical fixture, only the
                           boundary model changes. 2D's own historical control
                           was NEBB, which carries no zeroGradient-rho stomp.
  C. 3D, all-periodic y -- no wall at all.

Leg C is NOT a clean control: with no wall there is no momentum sink for the
body force, so the flow accelerates without bound by construction. It is
reported for completeness and must not be used to attribute the drift.

The amplitude column is reported against F*H^2/(8 nu), the plane-Poiseuille
value for the same driving force and half-height.
"""
from __future__ import annotations

import sys

import numpy as np
import taichi as ti

sys.path.insert(0, "src")

from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NU_LU = 0.1
FX_LU = 1e-4
NX, NY, NZ = 20, 16, 12
H_CELLS = NY - 1
U_MAX_THEORY = FX_LU * H_CELLS**2 / (8.0 * NU_LU)
DX, DT = 2.0e-4, 5.0e-5
STEPS = 8000
CHECKPOINTS = (500, 1000, 2000, 4000, 8000)


def build(model, y_bc):
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM3DSolver(NX * DX, NY * DX, NZ * DX, DX, DT, "f1c",
                    isThermal=False, isChemical=False,
                    collision_model=COLLISION_MODEL.BGK,
                    streaming_model=STREAMING_MODEL.AB)
    s.boundary_condition_model = model
    for face, bc in ((0, BC_FLOW.periodic), (1, BC_FLOW.periodic),
                     (2, y_bc), (3, y_bc),
                     (4, BC_FLOW.periodic), (5, BC_FLOW.periodic)):
        s.set_BC(face, bc)
    s.set_viscosity(NU_LU * DX * DX / DT)
    s.ext_f[None] = ti.Vector([FX_LU, 0.0, 0.0])
    s.init_simulation()
    return s


def march(s, steps=STEPS):
    hist = []
    for n in range(1, steps + 1):
        s.step()
        if n in CHECKPOINTS:
            hist.append((n, float(np.mean(s.rho.to_numpy()))))
    ux = s.v.to_numpy()[..., 0]                     # (NX, NY, NZ)
    prof = ux.mean(axis=(0, 2))                     # average x and z, keep y
    return hist, np.asarray(prof, dtype=np.float64)


def report(tag, hist, prof):
    first, last = hist[0], hist[-1]
    dn = last[0] - first[0]
    drift = (last[1] - first[1]) / dn if dn else float("nan")
    u_max = float(np.max(np.abs(prof)))
    err = (u_max - U_MAX_THEORY) / U_MAX_THEORY
    print()
    print("--- %s ---" % tag)
    for n, mean in hist:
        print("  step %-6d <rho> = %.12f" % (n, mean))
    print("  drift/step = %+.3e      u_max = %.8f (%+.3f%% vs Poiseuille theory)"
          % (drift, u_max, err * 100.0))
    return drift, err


if __name__ == "__main__":
    print("=== F1 control: NEBB wall and all-periodic vs NEE wall (3D, AB/BGK) ===")
    print("nu_lu=%g F_lu=%g NY=%d NX=%d NZ=%d  steps=%d  u_max_theory=%.8f"
          % (NU_LU, FX_LU, NY, NX, NZ, STEPS, U_MAX_THEORY))

    legs = [
        ("A. 3D NEE wall",
         *report("A. 3D NEE wall (no wall branch)",
                 *march(build(BC_MODEL.NEE, BC_FLOW.wall)))),
        ("B. 3D NEBB wall",
         *report("B. 3D NEBB wall (bounce-back, no rho stomp)",
                 *march(build(BC_MODEL.NEBB, BC_FLOW.wall)))),
        ("C. 3D all-periodic",
         *report("C. 3D all-periodic y (no wall at all -- NOT a clean control)",
                 *march(build(BC_MODEL.NEE, BC_FLOW.periodic)))),
    ]

    print()
    print("=== verdict ===")
    d_a = legs[0][1]
    for name, drift, _err in legs:
        print("  %-20s drift/step = %+.3e   (|ratio to A| = %.3g)"
              % (name, drift, abs(drift / d_a) if d_a else float("inf")))
    d_b = legs[1][1]
    print()
    print("  Leg C is not a valid control: with no wall the body force has no")
    print("  momentum sink and the flow accelerates without bound by construction.")
    if abs(d_b) < 0.05 * abs(d_a):
        print("  F1 ATTRIBUTED to the wall branch: the only difference between A")
        print("  and B is the boundary model, and the drift drops by %.0fx."
              % (abs(d_a / d_b) if d_b else float("inf")))
    else:
        print("  F1 NOT ATTRIBUTED: NEBB drifts comparably to NEE.")
