"""Audit finding F1, part 3: is the NEBB control's amplitude sane, or is NEBB itself off?

`bc_f1_wall_branch_control.py` attributed the 3D drift to the missing wall
branch using the NEBB control, because its drift collapses by 2178x while the
fixture is otherwise identical.  But that same control reported

    3D NEE  wall   u_max = 0.028491   (+1.301% vs F*H^2/(8 nu))
    3D NEBB wall   u_max = 0.014325   (-49.07%)

The drift verdict does not depend on the amplitude, but a control that is half
the analytic amplitude is not a healthy control: it may be wrong in some other
way that happens not to leak mass.  The 2D side is the reference here, because
the 2D NEE wall docstring records that NEBB walls gave the textbook amplitude
when the NEE wall did not.  So: run 2D at the SAME working point with NEE and
NEBB walls and see which one matches F*H^2/(8 nu).

If 2D NEBB matches and 3D NEBB does not, the amplitude gap is a 3D-only
finding (F8) and must be registered separately -- it does not weaken the F1
drift attribution, but it does mean NEBB is not a usable amplitude reference
in 3D.
"""
from __future__ import annotations

import sys

import numpy as np
import taichi as ti

sys.path.insert(0, "src")

from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NU_LU = 0.1
FX_LU = 1e-4
NX, NY = 20, 16
H_CELLS = NY - 1
U_MAX_THEORY = FX_LU * H_CELLS**2 / (8.0 * NU_LU)
DX, DT = 2.0e-4, 5.0e-5
STEPS = 8000
CHECKPOINTS = (500, 1000, 2000, 4000, 8000)


def build(model):
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM2DSolver(NX * DX, NY * DX, 1.0, DX, DT, "f1n2d",
                    False, False, False, False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    s.boundary_condition_model = model
    for face, bc in ((0, BC_FLOW.periodic), (1, BC_FLOW.periodic),
                     (2, BC_FLOW.wall), (3, BC_FLOW.wall)):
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
    ux = s.v.to_numpy()[..., 0, 0]          # (NX, NY)
    prof = ux.mean(axis=0)                  # average the periodic axis, keep y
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
    print("=== F1 part 3: 2D NEE vs NEBB amplitude at the shared working point ===")
    print("nu_lu=%g F_lu=%g NY=%d NX=%d steps=%d u_max_theory=%.8f"
          % (NU_LU, FX_LU, NY, NX, STEPS, U_MAX_THEORY))
    print("(3D reference: NEE +1.301%%, NEBB -49.068%% -- same fixture, "
          "bc_f1_wall_branch_control.py)")

    d_nee, e_nee = report("2D NEE wall", *march(build(BC_MODEL.NEE)))
    d_nebb, e_nebb = report("2D NEBB wall", *march(build(BC_MODEL.NEBB)))

    print()
    print("=== verdict ===")
    print("  2D NEE  drift/step = %+.3e   amplitude %+.3f%%" % (d_nee, e_nee * 100))
    print("  2D NEBB drift/step = %+.3e   amplitude %+.3f%%" % (d_nebb, e_nebb * 100))
    if abs(e_nebb) < 0.05 and abs(e_nee) < 0.05:
        print("  Both 2D models match Poiseuille => the 3D NEBB amplitude gap is")
        print("  3D-ONLY (F8): register it, and do NOT use 3D NEBB as an amplitude")
        print("  reference. The F1 drift attribution is unaffected.")
    elif abs(e_nee) < 0.05:
        print("  2D NEE matches but 2D NEBB does not => the NEBB amplitude gap is")
        print("  cross-format (2D and 3D both), i.e. a NEBB-wall convention issue,")
        print("  not a 3D-only defect. F1 drift attribution still unaffected.")
    else:
        print("  2D NEE itself misses the analytic amplitude at this point => the")
        print("  amplitude column is not diagnostic here; only the drift is.")
