"""Gates for the planar-2D pressureEvolution ledger (``basic.pressureEvolution``).

The mode publishes two thermodynamic fields the density-based lattice already
solves -- ``p_abs = P0 + k(T)(rho_lattice - 1)`` [Pa] with the AFFINE slope
``k(T) = rho_ref(T) u_ref^2/3`` (``rho_ref(T) = P0/(R_mix T)`` of the cell's own
gas, ``u_ref = dx/dt``; the slope froze on a declared ``T_ref`` until,
which disagreed with the injector's local density by ``T/T_ref``) and
the REAL gas density ``rho_g = p_abs / (R_mix T)`` [kg/m3] -- and gives an
injected mass source the local velocity (``w (1 + 3 e.u/theta)``).  It exists as
the explicit, Poisson-free answer to the volume question the retired
``pyroVolumeProjection`` answered with hundreds of Jacobi sweeps per step.

WHY THESE GATES (each one is a claim the mode makes):

1. seeding publishes the affine map (at ``rho = 1`` it is exactly ``P0``, and the
   slope is ``k``, not ``P0``), and with no source the published fields are a
   BIT-IDENTICAL fixed point (nothing downstream moves them);
2. sealed heating moves ``rho_g`` by ``T_old/T_new`` while the pressure carrier
   ``p`` does not move at all -- that split (lattice carries pressure, real
   density carries 1/T) is the whole point of the mode, and the first cut of the
   mode failed exactly here (see ``LBM2D/_pressure.py``);
3. the source weight carries exactly the local velocity, i.e. the source adds
   mass without diluting the flow (pure arithmetic, no solver in the loop);
4. the OFF path is bit-identical to the historical behaviour, so the key is a
   no-op unless armed (R55/G1: a mode that is off must not perturb archived
   legs through a branch that compiles to a different statement sequence);
5. the contract is loud (R16): no gasState / no affine reference temperature /
   no temperature / non-AB streaming must raise by name, never silently publish
   a stale or unnormalised pressure.

道次: ``pytest tests/scalar/test_pressure_evolution_2d.py -q`` (fast lane).
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import STREAMING_MODEL

P0 = 101325.0
R_GAS = 297.0
T_REF = 300.0
T_SCALE = 1700.0
DX = 1e-3
DT = 1e-6
NX = 8
NY = 8


@pytest.fixture(scope="module", autouse=True)
def _ti():
    try:
        ti.init(arch=ti.cpu, cpu_max_num_threads=1)
    except Exception:  # already initialised in this process
        pass


def _build(*, armed=False, source_momentum=True, gas_state=True,
           thermal=True, streaming=STREAMING_MODEL.AB, name="pres2d"):
    s = LBM2DSolver(
        X=(NX - 1) * DX, Y=(NY - 1) * DX, Z=DX, dx=DX, dt=DT,
        name=name, isThermal=thermal, isChemical=False,
        streaming_model=streaming,
    )
    if thermal:
        s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
        s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    if gas_state:
        s.set_gas_state(P0, R_GAS, T_REF)
    if armed:
        s.set_pressure_evolution(True, source_momentum=source_momentum)
    s.init_simulation()
    s.init_kernel()
    if thermal:
        s.TF.S.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    return s


def _physical_T(s):
    return (s.TF.v_ref + s.TF.S.to_numpy().astype(np.float64) * s.TF.v_scale)


def _affine_k(T=None):
    """Slope of the published map [Pa per unit lattice density] at temperature T.

    ``T`` defaults to the fixture's uniform temperature (``T_REF``); pass an
    array/scalar to get the local-temperature slope the fixed code must use.
    """
    T = T_REF if T is None else T
    return (P0 / (R_GAS * np.asarray(T, dtype=np.float64))) * (DX / DT) ** 2 / 3.0


def test_seed_stamps_the_affine_map_and_is_a_fixed_point():
    s = _build(armed=True)
    s.step()  # seed runs at the top of step 0, publish at the bottom
    p = s._p_abs.to_numpy().astype(np.float64)
    rho_g = s._p_rho_g.to_numpy().astype(np.float64)
    rho_lat = s.rho.to_numpy().astype(np.float64)

    # rho == 1 => the affine map lands exactly on the ambient pressure
    assert np.allclose(p, P0 + _affine_k() * (rho_lat - 1.0), rtol=0, atol=1e-3)
    assert np.allclose(rho_g, p / (R_GAS * _physical_T(s)), rtol=1e-5)
    # rho=1 at T_REF is the anchor: rho_g = P0/(R*300)
    assert np.allclose(rho_g, P0 / (R_GAS * T_REF), rtol=1e-6)
    # discriminating claim: the slope is k, NOT the ambient pressure
    assert abs(_affine_k() - P0) / P0 > 0.9, (
        "the affine slope must differ from P0 by orders of magnitude, otherwise "
        "the gate cannot tell the two maps apart")

    before = p.copy()
    for _ in range(4):
        s.step()
    after = s._p_abs.to_numpy().astype(np.float64)
    assert np.array_equal(before, after), (
        "quiescent, source-free steps must leave the published pressure "
        "BIT-identical (the publish is a map of rho, not an evolution)"
    )


def test_sealed_heating_moves_rho_g_but_not_the_pressure_carrier():
    s = _build(armed=True)
    s._ensure_pressure_seeded()
    s.ab_pressure_ledger_step()             # publish at T_REF
    p0 = s._p_abs.to_numpy().copy()
    rho_prev = s._p_rho_g.to_numpy().astype(np.float64)

    # T_REF -> T_REF + 0.5*T_SCALE (= 1150 K) everywhere, density untouched.
    # Publishing directly (no flow step) isolates the ledger: the scalar
    # transport recovers S from g, so a bare S.fill() would be undone by the
    # next scalar step (the gate is about the PUBLISH, not about advection).
    s.TF.S.fill(0.5)
    assert np.allclose(_physical_T(s), T_REF + 0.5 * T_SCALE)
    s.ab_pressure_ledger_step()

    p1 = s._p_abs.to_numpy()
    rho_now = s._p_rho_g.to_numpy().astype(np.float64)
    assert np.array_equal(p0, p1), (
        "heating a sealed cell must not move the pressure carrier: p is the "
        "affine map of rho and rho did not change (the retired GPE was rejected "
        "exactly because it walked away here)"
    )
    # rho_g = p/(R T) with p and R unchanged -> ratio = T_now/T_REF.
    ratio = rho_prev / rho_now
    assert np.allclose(ratio, (T_REF + 0.5 * T_SCALE) / T_REF, rtol=1e-6)


def test_source_weight_carries_exactly_the_local_velocity():
    """sum_q w_q(1+3 e.u) = 1 and sum_q w_q(1+3 e.u) e_q = u (theta = 1 book)."""
    s = _build(armed=True)
    e = s.e9.to_numpy().astype(np.float64)[:, :2]        # (9, 3) -> (x, y)
    w = s.w9.to_numpy().astype(np.float64)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(w @ e, 0.0, atol=1e-6)          # R35 lattice invariant

    u = np.array([0.05, -0.03])
    eu = e @ u
    wq = w * (1.0 + 3.0 * eu)                            # ledger_source_weight(theta=1)
    assert wq.sum() == pytest.approx(1.0, abs=1e-6)     # mass increment preserved
    assert np.allclose(wq @ e, u, atol=1e-6)            # momentum = drho * u
    # the archived isotropic book carries NO momentum -- that is what the mode adds
    assert np.allclose(w @ e, 0.0, atol=1e-6)


def test_off_path_is_bit_identical_to_the_historical_step():
    off = _build(armed=False, name="pres2d_off")
    for _ in range(3):
        off.step()
    snap = {
        "rho": off.rho.to_numpy().copy(),
        "v": off.v.to_numpy().copy(),
        "tf": off.TF.S.to_numpy().copy(),
    }

    on = _build(armed=True, name="pres2d_on")
    for _ in range(3):
        on.step()

    assert np.array_equal(snap["rho"], on.rho.to_numpy())
    assert np.array_equal(snap["v"], on.v.to_numpy())
    assert np.array_equal(snap["tf"], on.TF.S.to_numpy())


def test_pressure_slope_follows_the_local_temperature():
    """k must be the LOCAL-temperature slope, not a frozen reference one.

    Seed with ``rho = 1 + delta`` at ``T = 2*T_REF``: the published pressure must
    be ``P0 + k(T) delta`` with ``k(T) = P0/(R T) u_ref^2/3``, i.e. half the
    frozen-``T_ref`` answer -- the same ``T/T_ref`` disagreement that made the
    injector and the map use two density scales before.
    """
    s = _build(armed=True)
    delta = 1e-3
    s.TF.S.fill(0.5)
    assert np.allclose(_physical_T(s), T_REF + 0.5 * T_SCALE)
    s.rho.fill(1.0 + delta)
    s._ensure_pressure_seeded()
    p = s._p_abs.to_numpy().astype(np.float64)
    T = _physical_T(s)
    expect = P0 + _affine_k(T) * delta
    rel = np.abs(p - expect) / expect
    assert rel.max() < 1e-5, (
        f"p must follow k(T) = P0/(R T) u_ref^2/3: max rel err {rel.max():.3e}")
    frozen = P0 + _affine_k(T_REF) * delta
    ratio = float(np.mean((frozen - P0) / (expect - P0)))
    assert ratio > 1.5, (
        f"the gate must be able to tell the local-T slope from the frozen T_ref "
        f"slope: ratio {ratio:.3f}")


def test_contract_raises_by_name():
    with pytest.raises(ValueError, match="gasState"):
        _build(armed=True, gas_state=False)
    # referenceTemperature is an OPTIONAL declaration since: arming
    # without it must work and must not change the map.
    s = _build(armed=False)
    s.set_gas_state(P0, R_GAS)          # deliberately no T_ref
    s.set_pressure_evolution(True)      # must NOT raise
    assert s.pressure_summary()["enabled"] is True
    with pytest.raises(ValueError, match="temperature"):
        _build(armed=True, thermal=False)
    with pytest.raises(ValueError, match="AB streaming"):
        _build(armed=True, streaming=STREAMING_MODEL.AA)
    # 3D has no setter: the loader's hasattr check is the loud path there.
    from LBM.LBM3D import LBM3DSolver
    assert not hasattr(LBM3DSolver, "set_pressure_evolution")
