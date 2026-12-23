"""Regression: the ax scalar pipeline's implied radial operator is the
CYLINDRICAL finite-volume one — the C_r correction (L_r^FV − L_r^D2Q5) is
already embedded in the per-link F_des booking.

The blueprint claimed the closure's continuous limit "still
contains the spherical (2/r) term" and proposed adding S_H = −D·(∂H/∂r −
H/r) as an extra source.  This test measures the implied one-step operator
directly and refutes that claim: the realized per-cell ΔH matches the
cylindrical FV prediction to f32 round-off for TF, TS and species, and
differs from the raw-D2Q5 spherical prediction by ~2000x.  Adding C_r on
top would double-count (operator 2·FV − D2Q5) — exactly why the
face-flux trial diverged to the Trange ceiling.
"""
import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

NR, NZ = 24, 4
D_LU = 0.1


def _build(solid, thermal=True, chemistry=False):
    s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=4.0, nz=NZ, dx=1.0, dt=1.0,
                         isThermal=thermal, isChemical=chemistry,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.visco = 0.02
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    for face in range(4):
        if thermal:
            s.set_TF_BC(face, BC.zeroGradient)
            s.set_TS_BC(face, BC.zeroGradient)
        if chemistry:
            s.set_species_BC(face, BC.zeroGradient)
    if thermal:
        s.set_fluid_thermal_diff(D_LU)
        s.set_solid_thermal_diff(D_LU)
        s.set_fluid_capacity(1000.0)
        s.set_solid_capacity(1500.0)
    if chemistry:
        s.set_specie("N2", False, 28.0)
        s.set_specie("A", False, 100.0)
        s.set_inert_specie("N2")
        s.set_specie_diff("N2", D_LU)
        s.set_specie_diff("A", D_LU)
    s.solid.fill(solid)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    return s


def _predictions(field):
    nr = len(field)
    dH_cyl = np.zeros(nr)
    for i in range(nr):
        f_left = 0.0 if i == 0 else -D_LU * i * (field[i] - field[i - 1])
        f_right = 0.0 if i == nr - 1 else -D_LU * (i + 1) * (field[i + 1] - field[i])
        dH_cyl[i] = f_left - f_right
    dH_sph = np.zeros(nr)
    r = np.arange(nr, dtype=np.float64) + 0.5
    for i in range(1, nr - 1):
        lap = field[i + 1] - 2 * field[i] + field[i - 1]
        grad = (field[i + 1] - field[i - 1]) / 2.0
        dH_sph[i] = r[i] * D_LU * (lap + (2.0 / r[i]) * grad)
    dH_sph[0] = D_LU * (field[1] - field[0])
    dH_sph[nr - 1] = D_LU * r[nr - 1] * (field[nr - 2] - field[nr - 1])
    return dH_cyl, dH_sph


@pytest.fixture(scope="module", autouse=True)
def _ti_init():
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)


def _check(s, fields, field_ic):
    def col(i):
        return sum(float(f.to_numpy()[i, 0]) for f in fields)
    before = np.array([col(i) for i in range(NR)])
    s.set_time_lattice(1.0)
    s.step()
    after = np.array([col(i) for i in range(NR)])
    dH = after - before
    dH_cyl, dH_sph = _predictions(field_ic)
    err_cyl = float(np.abs(dH - dH_cyl).max())
    err_sph = float(np.abs(dH - dH_sph).max())
    print(f"\nimplied operator: max|dH-cyl|={err_cyl:.2e}  max|dH-sph|={err_sph:.2e}")
    assert err_cyl < 1e-4, f"operator deviates from cylindrical FV: {err_cyl:.2e}"
    assert err_cyl * 100 < err_sph, (
        f"operator matches the spherical D2Q5 form (err_sph={err_sph:.2e}) — "
        "the C_r correction is no longer embedded; do NOT re-add it as a source "
        "without re-deriving the closure")


def test_tf_radial_operator_is_cylindrical_fv():
    s = _build(solid=0.0)
    r = np.arange(NR, dtype=np.float64) + 0.5
    field = 1.0 + 0.3 * np.cos(np.pi * r / NR) + 0.1 * (r / NR) ** 2
    s.TF_S.from_numpy(np.repeat(field[:, None].astype(np.float32), NZ, axis=1))
    s.TS_S.fill(0.5)
    s.init_simulation()
    _check(s, list(s.TF_g_comp), field)


def test_ts_radial_operator_is_cylindrical_fv():
    s = _build(solid=1.0)
    r = np.arange(NR, dtype=np.float64) + 0.5
    field = 1.0 + 0.3 * np.cos(np.pi * r / NR) + 0.1 * (r / NR) ** 2
    s.TF_S.fill(0.5)
    s.TS_S.from_numpy(np.repeat(field[:, None].astype(np.float32), NZ, axis=1))
    s.init_simulation()
    _check(s, list(s.TS_g_comp), field)


def test_species_radial_operator_is_cylindrical_fv():
    s = _build(solid=0.0, thermal=False, chemistry=True)
    r = np.arange(NR, dtype=np.float64) + 0.5
    field = 1.0 + 0.3 * np.cos(np.pi * r / NR) + 0.1 * (r / NR) ** 2
    s.init_specie("N2", 1.0)
    s.init_specie("A", np.repeat(field[:, None].astype(np.float32), NZ, axis=1))
    s.init_simulation()
    _check(s, list(s.sp_g_comp[1]), field)
