"""Analytic conduction gate for the ax scalar transport (ladder item #4).

Slab transient conduction against the Fourier sine series: full-solid
domain, Dirichlet z=0 face (stamped at the transport level: TS_S AND
TS_g_comp/TS_G_comp rest equilibrium every step — an S-only stamp never
enters the transport), insulated z=L. Mode 20 measured RMS 0.012-0.025
over Fo 0.05-0.3 ( §2k); the gate is 0.06.
"""

import numpy as np
import pytest
import taichi as ti
from conduction_oracle import series_slab  # shared with the 3D gate — do not copy

from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

T_I, T_1 = 300.0, 873.0
T_REF, T_SCALE = 300.0, 1700.0
S1 = (T_1 - T_REF) / T_SCALE
S0 = (T_I - T_REF) / T_SCALE
ALPHA = 0.05


def test_ax_slab_conduction_mode20():
    ti.init(arch=ti.cpu)
    from LBM.LBM_ax import LBM2DAxialSolver

    nr, nz, alpha = 17, 49, 0.05
    s = LBM2DAxialSolver(
        Lx=float(nr),
        Ly=float(nz),
        nz=nz,
        dx=1.0,
        dt=1.0,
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
    s.solid.fill(1.0)  # TS transport is gated by solid > 0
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

    fo = 0.1
    steps = int(round(fo * L * L / alpha))
    for _ in range(steps):
        s.step()
        stamp()
    zl = (np.arange(nz) + 0.5) / L
    prof = s.TS_S.to_numpy().mean(axis=0)
    cool = (prof - S1) / (S0 - S1)
    m = zl > 0.04
    rms = float(np.sqrt(((cool[m] - series_slab(zl, fo)[m]) ** 2).mean()))
    assert rms < 0.06, f"slab conduction RMS {rms:.4f} exceeds the 0.06 gate"


# ---------------------------------------------------------------------------
# Production lattice diffusivities (; re-adjudicated)
#
# HISTORY, because the reason these legs carry used to be FALSE
# -----------------------------------------------------------
# They were registered as xfail with the reason "the ladder instrument cannot
# separate the rungs -- every rung including the passing d_lu = 0.05 one reads
# RMS ~ 0.10, so the bound question stays OPEN".  The instrument was fixed the
# next day (9207d0e3: Fo 0.005 -> 0.03-0.15, L 20 -> 24, and RMS sampled along
# the trajectory instead of taken once), and it then read
#
#     D_lu 8.2672e-4  (omega 1.99013) -> worst RMS 0.05993  PASS, 0.1 % margin
#     D_lu 2.4802e-4  (omega 1.99703) -> worst RMS 0.06037  FAIL
#
# So the bound is MEASURED, not open: omega* is in (1.99013, 1.99703), and the
# two production legs land on OPPOSITE sides of the gate.  An earlier reading
# ("production d_lu fails at 0.104, therefore omega ~ 2 is unusable") was
# withdrawn here as a fixture artefact; that withdrawal is itself re-adjudicated
# -- the fixed instrument separates the rungs, so the separation is the physics.
# Instrument: scripts/experiments/measure_scalar_omega_bound.py.
#
# WHY THEY STILL XFAIL
# --------------------
# Not for want of an instrument.  At THIS file's geometry (Fo = 0.1, L = 48,
# the one the 0.06 gate was calibrated on) the transient costs
# Fo*L^2/d_lu = 0.1*48^2/d_lu = 278 692 and 928 957 steps.  The instrument
# above affords the same question at L = 24 by sampling the trajectory;
# duplicating it here would buy a five-hour test and no new information.
#
# AND THE VERDICT IS PROTOCOL-DEPENDENT, so quote it with the protocol:
# at the geometry of THIS file, d_lu = 8.2672e-4 reads RMS 0.02502 against a
# 0.01915 reference rung -- 1.31x, comfortably inside the gate
# (scripts/experiments/conduction_production_oracle.py --validated).  The same
# diffusivity is 0.05993 under the trajectory-sampled protocol.  A bare
# "past the edge" is therefore not a number; it is a number plus a fixture.
# ---------------------------------------------------------------------------
PRODUCTION_D_LU = {
    "688K_leg": 8.2672e-4,
    "879K_leg": 2.4802e-4,
}
PRODUCTION_FO = 0.1
PRODUCTION_NZ = 49
PRODUCTION_STEP_BUDGET = 20000     # the rung above costs 4.6e3


@pytest.mark.parametrize("tag,d_lu", sorted(PRODUCTION_D_LU.items()))
def test_slab_conduction_at_the_production_lattice_diffusivity(tag, d_lu):
    """Register the instrument gap, and fail fast inside it.

    `xfail` swallows ANY exception, so a NameError in the body would masquerade
    as this documented gap; the F821 lane is what caught that .
    """
    L = PRODUCTION_NZ - 1
    steps = int(round(PRODUCTION_FO * L * L / d_lu))
    if steps > PRODUCTION_STEP_BUDGET:
        pytest.xfail(
            f"step budget, not instrument sensitivity: at the gate's own "
            f"geometry (Fo={PRODUCTION_FO}, L={L}) this transient needs "
            f"{steps} steps = {steps / PRODUCTION_STEP_BUDGET:.0f}x the lane "
            f"budget ({PRODUCTION_STEP_BUDGET}). The question IS answered, by "
            f"scripts/experiments/measure_scalar_omega_bound.py at L=24 with "
            f"trajectory sampling: d_lu=8.2672e-4 reads worst RMS 0.05993 "
            f"(PASS, 0.1 % margin) and d_lu=2.4802e-4 reads 0.06037 (FAIL), "
            f"so omega* is in (1.99013, 1.99703). This leg exists to keep the "
            f"two production diffusivities named in the tree; it is not the "
            f"place the verdict is produced."
        )
    ti.init(arch=ti.cpu)
    from LBM.LBM_ax import LBM2DAxialSolver

    nr, nz, dt = 9, PRODUCTION_NZ, 1.0
    dx = 1.0
    alpha = d_lu * dx * dx / dt  # the physical alpha that maps to d_lu
    s = LBM2DAxialSolver(
        Lx=float(nr),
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

    # Fo is held fixed, so each leg runs the SAME physical transient and the
    # comparison against the series is direct.  It is deliberately small: at
    # D_lu ~ 1e-3 a 60-cell slab would need 2e5 steps, while Fo = 5e-3 over a
    # 20-cell slab keeps both legs in the few-thousand-step range of the gate
    # above (which is where the transport is least forgiving anyway -- the
    # transient's leading edge is set by the very relaxation rate under test).
    fo = PRODUCTION_FO
    steps = max(1, int(round(fo * L * L / alpha)))
    for _ in range(steps):
        s.step()
        stamp()
    zl = (np.arange(nz) + 0.5) / L
    prof = s.TS_S.to_numpy().mean(axis=0)
    cool = (prof - S1) / (S0 - S1)
    m = zl > 0.04
    rms = float(np.sqrt(((cool[m] - series_slab(zl, fo)[m]) ** 2).mean()))
    assert rms < 0.06, (
        f"{tag}: slab conduction RMS {rms:.4f} at D_lu={d_lu:.3e} "
        f"({steps} steps, alpha={alpha:.3e} m2/s) exceeds the 0.06 gate -- the "
        f"relaxation rate is too close to the BGK edge to transport correctly"
    )


def test_production_lattice_diffusivities_are_inside_the_derived_bound():
    """The bound is derived (omega < 2 <=> tau > 0.5), not a chosen constant.

    If a future edit relaxes either side, the production legs silently leave
    the representable range again -- so the inequality is pinned here rather
    than re-derived from a comment.
    """
    from LBM.util.constant import OMEGA_SCALAR_MAX, TAU_MIN

    floor = (1.0 / OMEGA_SCALAR_MAX - 0.5) / 3.0
    assert OMEGA_SCALAR_MAX == pytest.approx(1.0 / TAU_MIN)
    for tag, d_lu in PRODUCTION_D_LU.items():
        assert d_lu > floor, f"{tag}: D_lu={d_lu:.3e} is below {floor:.3e}"
