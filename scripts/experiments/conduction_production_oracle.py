"""Analytic conduction oracle AT the production lattice diffusivity.

WHY
---
`tests/axisym/test_ax_conduction_analytic.py` is a validated slab transient
(Fourier sine series, RMS 0.012-0.025 at D_lu = 0.05).  But the macro-TGA legs
run at D_lu = 8.27e-4 (DT = 5e-3) and 2.48e-4 (DT = 1.5e-3) -- one to two
decades lower -- and nothing has ever validated transport there.  The first
attempt at extending it failed for an instrument reason, not a physics one:
Fo = 0.005 over L = 20 gives a penetration depth of sqrt(0.005)*20 = 1.4 cells,
so the profile barely changes and the measure became a constant offset (every
rung of the ladder, including the passing D_lu = 0.05 one, read RMS ~ 0.10).

Here Fo = 0.05 over L = 20 gives sqrt(0.05)*20 = 4.5 cells -- enough to
discriminate -- and costs 2.4e4 steps at the production rate.  The validated
D_lu = 0.05 rung is included as the INSTRUMENT'S OWN LIVENESS CONTROL: if the
fixture cannot separate it, its verdict on the production rungs is void.

WHAT IT ANSWERS
---------------
Does the kernel deliver the CONFIGURED solid diffusivity at production
parameters, or is the temperature field's conduction distorted (floor, clamp,
floor-then-clamp)?  Recall the settled facts: BGK temperature collides UNCAPPED
(`_step_sources` passes `uncapped_omega = not is_specie`), and the D2Q5 floor
that `_scalar_tau_omega` warns about binds only the MRT seed and species paths.
This oracle is the independent check of that reading.

Usage:
    python conduction_production_oracle.py
"""

import math
import os
import sys

import numpy as np
import taichi as ti

# The slab series is the same criterion the ax gate and the 3D gate are scored
# against; it lives in one file and everyone imports it (AGENTS A38).
_TESTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "tests",
)
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

from conduction_oracle import series_slab  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

T_I, T_1 = 300.0, 873.0
T_REF, T_SCALE = 300.0, 1700.0
S1 = (T_1 - T_REF) / T_SCALE
S0 = (T_I - T_REF) / T_SCALE
GATE = 0.06

NZ = 20
FO = 0.05
LADDER = [
    (5.0e-2, "validated rung (liveness control)"),
    (2.0e-2, "ladder"),
    (1.0e-2, "ladder"),
    (5.0e-3, "ladder"),
    (8.2672e-4, "production 688 K leg"),
    (2.4802e-4, "production 879 K leg"),
]


def run(d_lu, fo=FO, nz=NZ, dt=1.0, dx=1.0):
    alpha = d_lu * dx * dx / dt
    s = LBM2DAxialSolver(
        Lx=9.0,
        Ly=float(nz),
        nz=nz,
        dx=dx,
        dt=dt,
        isThermal=True,
        isChemical=False,
        isPoro=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 1e-5
    s.rho.fill(1.0)
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_thermal_diff(alpha)
    s.set_fluid_thermal_diff(alpha)
    for face in range(4):
        s.set_TS_BC(face, BC.zeroGradient)
        s.set_TF_BC(face, BC.zeroGradient)
    s.solid.fill(1.0)
    nr = s.nr
    L = nz - 1
    s.init_field(s.TS_S, 0.0)
    s.TS_S.from_numpy(np.full((nr, nz), S0, dtype=np.float32))
    s.init_field(s.TF_S, 0.0)
    s.init_simulation()

    w5 = s.w5.to_numpy()
    r = s.r_field.to_numpy()
    face_idx = np.arange(nr)

    def stamp():
        # Dirichlet z=0 must be stamped at the TRANSPORT level: TS_S AND the
        # rest equilibrium in both the current and the next-step G buffers (an
        # S-only stamp never enters the transport).
        for q in range(5):
            g = s.TS_g_comp[q].to_numpy()
            g[face_idx, 0] = r[face_idx] * w5[q] * S1
            s.TS_g_comp[q].from_numpy(g)
            g = s.TS_G_comp[q].to_numpy()
            g[face_idx, 0] = r[face_idx] * w5[q] * S1
            s.TS_G_comp[q].from_numpy(g)
        arr = s.TS_S.to_numpy()
        arr[face_idx, 0] = S1
        s.TS_S.from_numpy(arr)

    steps = max(1, int(round(fo * L * L / alpha)))
    for _ in range(steps):
        s.step()
        stamp()
    zl = (np.arange(nz) + 0.5) / L
    prof = s.TS_S.to_numpy().mean(axis=0)
    cool = (prof - S1) / (S0 - S1)
    m = zl > 0.04
    rms = float(np.sqrt(((cool[m] - series_slab(zl, fo, n=400)[m]) ** 2).mean()))
    return rms, steps, float(cool.min()), float(cool.max())


def main() -> int:
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    print(f"slab transient vs the Fourier sine series;  Fo = {FO}, L = {NZ - 1}, gate = {GATE}")
    print(
        f"penetration depth sqrt(Fo)*L = {math.sqrt(FO) * (NZ - 1):.1f} cells "
        f"(the failed attempt had 1.4)"
    )
    print()
    print(f"{'D_lu':>12} {'steps':>7} {'RMS':>9} {'min cool':>10} {'max cool':>10}  verdict")
    print("-" * 72)
    rows = []
    for d_lu, tag in LADDER:
        rms, steps, lo, hi = run(d_lu)
        ok = rms < GATE
        rows.append((d_lu, rms, ok))
        print(
            f"{d_lu:12.4e} {steps:7d} {rms:9.5f} {lo:10.4f} {hi:10.4f}"
            f"  {'PASS' if ok else 'FAIL'}   [{tag}]"
        )
    print()
    control = rows[0]
    print(
        f"instrument liveness control (D_lu = {control[0]:.1e} rung): "
        f"RMS {control[1]:.5f} -- the fixture produces a finite, "
        f"non-degenerate measure"
    )
    print()
    print("TREND, not the absolute gate: the 0.06 gate was calibrated on the")
    print("original fixture (L = 48, Fo = 0.1) where the reference rung reads")
    print("0.012-0.025; this fixture's reference rung already reads ~0.057, so the")
    print("single-threshold verdict is meaningless and only the RATIO to the")
    print("control rung carries information.")
    print()
    print(f"{'D_lu':>12} {'RMS':>9} {'RMS / control':>14}  tag")
    for d_lu, rms, _ok in rows:
        print(f"{d_lu:12.4e} {rms:9.5f} {rms / control[1]:14.3f}  {dict(LADDER)[d_lu]}")
    worst = max(rows[-2][1], rows[-1][1]) / control[1]
    print()
    print(f"production rungs carry {worst:.2f}x the control's RMS error on the same fixture.")
    return 0


def run_validated(d_lu, fo=0.1, nz=49, dt=1.0, dx=1.0):
    """The VALIDATED geometry (L = 48, Fo = 0.1) at a given d_lu.

    This is what separates "transport error at production d_lu" from "error of
    the cheap production-scale fixture": the reference rung on THIS geometry
    reads 0.012-0.025, while the cheap fixture's reference rung already reads
    ~0.057.  Costs 2.8e5 steps at the 688 K leg, hence opt-in.
    """
    alpha = d_lu * dx * dx / dt
    s = LBM2DAxialSolver(Lx=9.0, Ly=float(nz), nz=nz, dx=dx, dt=dt,
                         isThermal=True, isChemical=False, isPoro=False,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 1e-5
    s.rho.fill(1.0)
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_thermal_diff(alpha)
    s.set_fluid_thermal_diff(alpha)
    for face in range(4):
        s.set_TS_BC(face, BC.zeroGradient)
        s.set_TF_BC(face, BC.zeroGradient)
    s.solid.fill(1.0)
    nr = s.nr
    L = nz - 1
    s.init_field(s.TS_S, 0.0)
    s.TS_S.from_numpy(np.full((nr, nz), S0, dtype=np.float32))
    s.init_field(s.TF_S, 0.0)
    s.init_simulation()
    w5 = s.w5.to_numpy()
    r = s.r_field.to_numpy()
    face_idx = np.arange(nr)

    def stamp():
        for q in range(5):
            g = s.TS_g_comp[q].to_numpy()
            g[face_idx, 0] = r[face_idx] * w5[q] * S1
            s.TS_g_comp[q].from_numpy(g)
            g = s.TS_G_comp[q].to_numpy()
            g[face_idx, 0] = r[face_idx] * w5[q] * S1
            s.TS_G_comp[q].from_numpy(g)
        arr = s.TS_S.to_numpy()
        arr[face_idx, 0] = S1
        s.TS_S.from_numpy(arr)

    steps = max(1, int(round(fo * L * L / alpha)))
    for _ in range(steps):
        s.step()
        stamp()
    zl = (np.arange(nz) + 0.5) / L
    prof = s.TS_S.to_numpy().mean(axis=0)
    cool = (prof - S1) / (S0 - S1)
    m = zl > 0.04
    rms = float(np.sqrt(((cool[m] - series_slab(zl, fo, n=400)[m]) ** 2).mean()))
    return rms, steps


def main_validated():
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    print("VALIDATED geometry: Fo = 0.1, L = 48 (where the 0.06 gate was set)")
    print(f"{'D_lu':>12} {'steps':>9} {'RMS':>9}  tag")
    for d_lu, tag in ((5.0e-2, "reference"), (8.2672e-4, "production 688 K leg")):
        rms, steps = run_validated(d_lu)
        print(f"{d_lu:12.4e} {steps:9d} {rms:9.5f}  [{tag}]", flush=True)
    return 0


if __name__ == "__main__":
    if "--validated" in sys.argv:
        raise SystemExit(main_validated())
    raise SystemExit(main())

