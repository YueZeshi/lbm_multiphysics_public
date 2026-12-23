#!/usr/bin/env python
"""2D AB+BGK thermal Dirichlet slab — is the checkerboard a fixture default?

Trigger: the repo's own `scripts/validate_physics.py` gate (non-fatal step 3) reports

    [FAIL] AB+BGK  thermal  RMSE=0.5007, monotonic=False
    [FAIL] AA+MRT  thermal  RMSE=0.0533, monotonic=True
    [WARN] AA+BGK / AB+MRT / SLBM+BGK thermal RMSE 0.0449 / 0.0492 / 0.0471 (monotonic)

Only AB+BGK — the production combination — is catastrophically off, with an EXACT
0/1 alternating column (measured: profile = 0.8, 0, 1, 1, 0, 0, ..., 1, 0.2 after
2000 steps; starts from a uniform 0.5).  Pre-existing, not a branch regression:
the same script and the same fixture give the same numbers on `0bfc759d` (before
the A1 renames) and on develop's tip `18882bbc`.

The fixture never sets a diffusivity, so the run starts at the f32 floor warning:
    ScalarField 'Temperature of Fluid': D_lu=3e-05 < 0.0042735 -> diffusion floor
    at omega=1.95 raises the effective diffusivity
i.e. the thermal collision is pinned at omega ~ 1.95 (over-relaxed), which is
exactly the regime where an even-odd (checkerboard) mode is least damped.

Pre-registered readings (written before running):
  A (D set above the floor, everything else identical)
    A1 monotonic + linear  -> the FAIL is a FIXTURE-DEFAULT artifact: the
                              validator asks for a diffusivity below the
                              reachable window, the floor clamps omega to 1.95,
                              and the fixture's own request is unsatisfiable.
                              Then the fix belongs in the script (declare D),
                              not in the solver.
    A2 still checkerboard  -> a genuine AB+BGK thermal instability; B decides the
                              driver.
  B (A + exchangeCoef = 0, isolating the fluid-solid exchange from the transport)
    B1 clean while A2 dirty -> the default TS/TF exchange is the driver.
    B2 dirty as well        -> transport/collision itself (omega clamp).

Usage:  .venv/Scripts/python.exe scripts/experiments/lbm2d_thermal_slab_floor_probe.py
"""

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NX = 20
T_HOT, T_COLD = 0.8, 0.2


def run(label, fluid_diff=None, solid_diff=None, zero_exchange=False,
        steps=2000, stream=STREAMING_MODEL.AB, coll=COLLISION_MODEL.BGK):
    ti.init(arch=ti.cpu)
    s = LBM2DSolver(X=NX, Y=20, streaming_model=stream, collision_model=coll,
                    isThermal=True)
    for face in range(4):
        s.set_BC(face, BC_FLOW.wall)
    s.set_solid_Trange([300, 1300])
    s.set_fluid_Trange([300, 1300])
    if fluid_diff is not None:
        s.set_fluid_thermal_diff(fluid_diff)
    if solid_diff is not None:
        s.set_solid_thermal_diff(solid_diff)
    if zero_exchange:
        s.TS.exchangeCoef.fill(0.0)
    s.TF.S.fill(0.5)
    s.TS.S.fill(0.5)
    s.TF.BC[0] = BC.fixedValue
    s.TF.s_BC[0] = T_HOT
    s.TF.BC[1] = BC.fixedValue
    s.TF.s_BC[1] = T_COLD
    s.TS.BC[0] = BC.fixedValue
    s.TS.s_BC[0] = T_HOT
    s.TS.BC[1] = BC.fixedValue
    s.TS.s_BC[1] = T_COLD
    s.init_simulation()
    s.init_kernel()
    for _ in range(steps):
        s.step()
    tf = s.TF.S.to_numpy()[:, 10, 0].astype(np.float64)
    analytic = np.linspace(T_HOT, T_COLD, NX)
    rmse = float(np.sqrt(np.mean((tf - analytic) ** 2)))
    mono = bool(all(tf[i] >= tf[i + 1] - 1e-6 for i in range(NX - 1)))
    # alternating-mode amplitude: mean of the even/odd sub-lattice difference
    alt = float(np.abs(tf[0::2].mean() - tf[1::2].mean()))
    print(f"{label:26s} RMSE={rmse:.4f} monotonic={mono} alt_mode={alt:.4f} "
          f"min={tf.min():.3f} max={tf.max():.3f} head={np.round(tf[:5], 3)} "
          f"tail={np.round(tf[-3:], 3)}")
    return rmse, mono, alt


if __name__ == "__main__":
    print("A0 validator fixture as-is (D unset -> floor, omega~1.95)")
    run("A0 default(no D)")
    print("\nA = same fixture with the diffusivity declared above the floor")
    run("A  D=0.05", fluid_diff=0.05, solid_diff=0.05)
    print("\nA' = declared D but a coarse value near the floor")
    run("A' D=0.01", fluid_diff=0.01, solid_diff=0.01)
    print("\nB = A with the fluid-solid exchange switched off")
    run("B  D=0.05 x=0", fluid_diff=0.05, solid_diff=0.05, zero_exchange=True)
    print("\ncontrol = AA+BGK with the validator's own defaults (it reported WARN only)")
    run("C  AA+BGK default", stream=STREAMING_MODEL.AA)
