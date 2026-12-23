"""Axisymmetric infinite-cylinder radial conduction gate.

Pure conduction (no flow), full-solid domain.  The outer radial face is held at
T_1 (Dirichlet) every step; r = 0 is the axis (symmetry); the axial direction is
insulated (zeroGradient) and initialised uniform so the field stays radial-only.
This is exactly the 1D radial problem the AX *cylindrical* conduction operator
solves, so it is checked against the Carslaw-Jaeger infinite-cylinder series
(``series_cylinder_dirichlet`` in ``conduction_oracle``) -- NOT the spherical
series, which needs the spherical Laplacian 1/r^2 d/dr(r^2 dT/dr), a different
operator (see the oracle header for the full distinction).

Quantitative metric: RMS of (reduced LBM radial profile - analytic series) over
the interior cells, r/R in (0.04, 0.96) -- the same sampling protocol as the AX
slab gate, which excludes the near-surface / near-axis cells the one-step
stencil cannot represent.  The gate is the threshold GATE_RMS below.
"""

import numpy as np
import pytest
import taichi as ti
from conduction_oracle import cylinder_conduction_rms, series_cylinder_dirichlet

from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

T_REF, T_SCALE = 300.0, 1700.0
ALPHA = 0.05
# heating: T_1 > T_I (cold particle warmed by hot bath)
T_I_HOT_BATH, T_1_HOT_BATH = 300.0, 873.0
S0_HEAT = (T_I_HOT_BATH - T_REF) / T_SCALE
S1_HEAT = (T_1_HOT_BATH - T_REF) / T_SCALE
# cooling: T_1 < T_I (hot particle quenched by cold bath)
T_I_COLD_BATH, T_1_COLD_BATH = 873.0, 300.0
S0_COOL = (T_I_COLD_BATH - T_REF) / T_SCALE
S1_COOL = (T_1_COLD_BATH - T_REF) / T_SCALE

# Measured RMS on the first run: heating Fo=0.10 -> 0.0146, cooling Fo=0.10 ->
# 0.0247, sweep Fo in {0.05,0.15,0.40} -> {0.0164,0.0137,0.0069}.  The 0.05
# gate is ~2x the worst measured value (consistent with the slab gate's 0.06).
GATE_RMS = 0.05


def _run_cylinder(fo, nr=40, nz=5, s0=S0_HEAT, s1=S1_HEAT):
    """Run a no-flow AX cylinder-conduction transient; return (rms, r_over_R, theta)."""
    ti.init(arch=ti.cpu)
    from LBM.LBM_ax import LBM2DAxialSolver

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
    s.set_solid_thermal_diff(ALPHA)
    s.set_fluid_thermal_diff(ALPHA)
    for face in range(4):
        s.set_TS_BC(face, BC.zeroGradient)
        s.set_TF_BC(face, BC.zeroGradient)
    s.solid.fill(1.0)  # TS transport is gated by solid > 0
    nr = s.nr
    s.init_field(s.TS_S, 0.0)
    s.TS_S.from_numpy(np.full((nr, nz), s0, dtype=np.float32))
    s.init_field(s.TF_S, 0.0)
    s.init_simulation()

    w5 = s.w5.to_numpy()
    r = s.r_field.to_numpy()

    # Hold the OUTER radial face (i = nr-1) at T_1 every step.
    def stamp():
        for q in range(5):
            g = s.TS_g_comp[q].to_numpy()
            g[nr - 1, :] = r[nr - 1] * w5[q] * s1
            s.TS_g_comp[q].from_numpy(g)
            g = s.TS_G_comp[q].to_numpy()
            g[nr - 1, :] = r[nr - 1] * w5[q] * s1
            s.TS_G_comp[q].from_numpy(g)
        arr = s.TS_S.to_numpy()
        arr[nr - 1, :] = s1
        s.TS_S.from_numpy(arr)

    steps = int(round(fo * nr * nr / ALPHA))
    for _ in range(steps):
        s.step()
        stamp()

    prof = s.TS_S.to_numpy().mean(axis=1)        # radial profile (mean over z)
    theta = (prof - s1) / (s0 - s1)             # reduced temperature
    r_over_R = (np.arange(nr) + 0.5) / nr
    rms = cylinder_conduction_rms(r_over_R, theta, fo)
    return rms, r_over_R, theta


def test_ax_cylinder_conduction_heating():
    fo = 0.10
    rms, r_over_R, theta = _run_cylinder(fo, s0=S0_HEAT, s1=S1_HEAT)
    ref = series_cylinder_dirichlet(r_over_R, fo)
    print(f"[ax cylinder / heating] Fo={fo:.2f}  RMS={rms:.4f}  "
          f"theta_centre(LBM)={theta[0]:.4f}  theta_centre(analytic)="
          f"{ref[0]:.4f}")
    assert rms < GATE_RMS, f"cylinder heating RMS {rms:.4f} > gate {GATE_RMS}"


def test_ax_cylinder_conduction_cooling():
    fo = 0.10
    rms, r_over_R, theta = _run_cylinder(fo, s0=S0_COOL, s1=S1_COOL)
    ref = series_cylinder_dirichlet(r_over_R, fo)
    print(f"[ax cylinder / cooling] Fo={fo:.2f}  RMS={rms:.4f}  "
          f"theta_centre(LBM)={theta[0]:.4f}  theta_centre(analytic)="
          f"{ref[0]:.4f}")
    assert rms < GATE_RMS, f"cylinder cooling RMS {rms:.4f} > gate {GATE_RMS}"


@pytest.mark.parametrize("fo", [0.05, 0.15, 0.40])
def test_ax_cylinder_conduction_fo_sweep(fo):
    """Transient sweep: the LBM RMS should stay bounded across Fo."""
    rms, r_over_R, theta = _run_cylinder(fo, s0=S0_HEAT, s1=S1_HEAT)
    print(f"[ax cylinder / sweep] Fo={fo:.2f}  RMS={rms:.4f}")
    assert rms < GATE_RMS, f"cylinder Fo={fo} RMS {rms:.4f} > gate {GATE_RMS}"
