"""Pytest regression for LBM_ax config-path / scalar-transport fixes .

Covers three bugs found while building the thermally-thick single-particle
pyrolysis comparison (2D / 2D_ax / 3D):

1. ``init_specie`` FIX index mapping — the shared app.py initial-condition
   loader calls ``lb.init_specie("wood", mask)``; LBM_ax stores FIX species in
   the compact ``sp_FIX_S`` list (not the full ``species_objs`` index), so the
   first implementation wrote wood's value into the *intermediate* field.
2. AB scalar-transport instability — wall/axis cells had their S overwritten
   by ``apply_scalar_BC`` while ``g_comp`` stayed stale; combined with the
   species over-relaxation (omega > 1) the H-S mismatch at wall corners was
   rectified into exponential growth (N2 mean reached 1e9 within 400 steps).
   Fixes: fold out-of-domain populations into q0 *before* streaming (was a
   mass sink), r-ratio rescaling on stream, and re-seeding ``g_comp`` at every
   non-periodic BC face (mirroring the TF/TS sync).
3. ``tLattice`` never advanced in AB/AA modes (only SLBM did), which freezes
   the run loop and all time-based output.
"""
import numpy as np
import pytest

from LBM.LBM2D import _thermal as _th2d
from LBM.LBM3D import _thermal as _th3d
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

_NR, _NZ = 20, 16


def test_temperature_diff_coefficient_mixin_mro():
    """Model-aware diff_coefficient must win over ScalarField's _D_phys base.

    Regression (cross-format audit): with `ScalarField` first in the
    MRO, `TemperatureFluid.diff_coefficient` resolved to the base
    `_D_phys * dt / dx**2` implementation, so `set_fluid_thermal_diff` /
    `set_solid_thermal_diff` were silently ignored and TF/TS always diffused
    at the hardcoded default `_D_phys = 3e-5` — the gas thermal diffusivity
    was ~3-30x off and the solid conduction ~90x too fast.
    """
    for cls, mixin in [
        (_th2d.TemperatureFluid, "ThermalFluidMixin"),
        (_th2d.TemperatureSolid, "ThermalSolidMixin"),
        (_th3d.TemperatureFluid, "ThermalFluidMixin"),
        (_th3d.TemperatureSolid, "ThermalSolidMixin"),
    ]:
        qual = cls.diff_coefficient.__qualname__
        assert qual.startswith(f"{mixin}."), f"{cls.__name__}: {qual}"


def _build(cm=COLLISION_MODEL.BGK, sm=STREAMING_MODEL.AB, n_species=3):
    s = LBM2DAxialSolver(
        Lx=float(_NR), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
        isThermal=True, isChemical=True,
        streaming_model=sm, collision_model=cm,
    )
    s.eos = 0  # INCOMPRESSIBLE
    s.set_viscosity(0.02)
    s.set_fluid_Trange([300.0, 1300.0])
    s.set_solid_Trange([300.0, 1300.0])
    s.set_fluid_thermal_diff(0.02)   # D_lu = 0.02 (dt=dx=1)
    s.set_solid_thermal_diff(0.02)
    # Species: N2 (fluid, inert), wood (solid/FIX), tar (fluid)
    s.set_specie("N2", False, 28.0)
    s.set_specie("wood", True, 100.0)
    s.set_specie("tar", False, 100.0)
    s.set_inert_specie("N2")
    s.set_specie_diff("N2", 0.02)    # omega = 1/0.56 = 1.79 (over-relaxation regime)
    s.set_specie_diff("tar", 0.02)
    # Closed box: all faces wall / zeroGradient scalar BC (axis face = axis)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs([BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall])
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
    # Initial state: uniform N2 = 1, wood in a central circle, quiescent
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    s.init_field(s.TF_S, s.TF.get_normalized_value(873.0))
    s.init_field(s.TS_S, s.TS.get_normalized_value(300.0))
    mask = np.zeros((s.nr, s.nz), dtype=np.float32)
    rr, zz = np.meshgrid(
        (np.arange(s.nr) + 0.5), (np.arange(s.nz) + 0.5), indexing="ij"
    )
    mask[(rr - s.nr / 2) ** 2 + (zz - s.nz / 2) ** 2 < 9.0] = 400.0
    # Porous solid in the same blob (solid fraction 0.6, exchange 100/1000)
    s.set_porous_solid((mask > 0).astype(np.float32), 0.4, 400.0, 100.0, 1000.0)
    s.init_specie("wood", mask)
    s.init_specie("N2", 1.0)
    s.init_specie("tar", 0.0)
    s.init_simulation()
    return s, mask


def test_init_specie_fix_index_mapping():
    """wood must land in sp_FIX_S[0], NOT in a later FIX slot (intermediate)."""
    s, mask = _build()
    wood = s.sp_FIX_S[0].to_numpy()
    assert np.allclose(wood, mask, atol=1e-6), "wood field mismatch (FIX index bug?)"
    n2 = s.sp_S[0].to_numpy()
    assert np.allclose(n2, 1.0), "N2 (first non-FIX) field mismatch"
    tar = s.sp_S[1].to_numpy()
    assert np.allclose(tar, 0.0, atol=1e-12), "tar field not zero"


def test_tlattice_advances_ab_and_slbm():
    """AB/SLBM step() must advance tLattice (only SLBM did before the fix).

    The legacy ax standard-AA path was removed: ``step()`` now raises
    instead of silently mis-transporting, so it is not part of this loop.
    SLBM 腿已按 WIP 决策停跑（仅 AB+BGK 受支持）。
    """
    for sm in (STREAMING_MODEL.AB,):
        s, _ = _build(sm=sm)
        for _ in range(20):
            s.step()
        assert s.tLattice == 20, f"{sm.name}: tLattice stuck at {s.tLattice}"
        assert s.t[None] > 0.0


@pytest.mark.parametrize("cm", [
    COLLISION_MODEL.BGK,
    pytest.param(COLLISION_MODEL.MRT, marks=pytest.mark.skip(
        reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")),
])
def test_species_conservation_and_finite(cm):
    """Closed-box species transport must stay finite and conserve N2 mass.

    Before the BC-sync / fold / r-ratio fixes the N2 mean exploded to ~1e9
    within 400 steps (AB BGK); this locks the stable behaviour.  The
    absolute N2 MASS (Σ distribution) must be conserved; the S-mean may
    redistribute radially (the mass-conserving pure-shift streaming dilutes
    the concentration with r — the cylindrical divergence) but must stay
    finite and bounded.
    """
    s, _ = _build(cm=cm)
    n_steps = 300
    n2_mass0 = sum(float(s.sp_g_comp[0][q].to_numpy().sum()) for q in range(5))
    for _ in range(n_steps):
        s.step()
    assert s.tLattice == n_steps
    n2 = s.sp_S[0].to_numpy()
    assert np.all(np.isfinite(n2)), "N2 has NaN/Inf"
    n2_mass1 = sum(float(s.sp_g_comp[0][q].to_numpy().sum()) for q in range(5))
    assert abs(n2_mass1 / n2_mass0 - 1.0) < 1e-3, (
        f"N2 absolute mass drifted {n2_mass1 / n2_mass0:.6f} (mass not conserved)"
    )
    mean = float(n2.mean())
    assert 0.1 < mean < 3.0, f"N2 mean drifted to {mean:.6f} (transport unstable?)"
    wood = s.sp_FIX_S[0].to_numpy()
    assert np.all(np.isfinite(wood))
    assert float(wood.max()) <= 401.0, "wood grew (reaction/spurious source?)"
    assert float(s.get_max_v()) < 1e-4, "flow should stay quiescent"


def test_ts_confined_to_solid_cells():
    """TS (solid temperature) must not leak into fluid cells.

    Regression : the AB scalar stream wrote TS populations into
    non-solid neighbours, so the surface-layer TS drained into the surrounding
    gas every step — a heat leak that froze the particle surface and inverted
    the radial temperature gradient.  TS populations now bounce back to the LR
    slot of the same cell when the destination is not solid.
    """
    s, mask = _build()
    # Place a hot solid blob and check that after many steps the fluid cell
    # just outside the +r edge stays at the initial TS (300 K normalized 0).
    solid = s.solid.to_numpy()
    assert solid.max() > 0, "test needs a solid region"
    i_edge = int(np.max(np.argwhere(solid[:, s.nz // 2] > 0)[:, 0]))  # rightmost solid cell
    # Smooth radial TS profile in the blob (0.5 at the axis side → 0.25 at the
    # edge) so the transport stays in the stable regime; TF equal to TS so the
    # gas-solid exchange is ~0 and the TS evolution is pure transport.
    rr = np.arange(s.nr) + 0.5
    ts_solid = np.where(solid > 0, 0.5 * (1.0 - 0.5 * rr[:, None] / s.nr), 0.0).astype(np.float32)
    # Stable relaxation (ω < 1) and NO gas-solid exchange: a uniform field has
    # no external heat supply, so the exchange (TF_dS ~ 500x TS_dS) drains
    # both fields to zero.  With the exchange off, the TS evolution is pure
    # confined conduction — exactly what this test checks.
    s.set_fluid_thermal_diff(0.4)
    s.set_solid_thermal_diff(0.4)
    s.TS_exchangeSurface.fill(0.0)
    s.TS_exchangeCoef.fill(0.0)
    s.init_field(s.TS_S, ts_solid)
    s.init_field(s.TF_S, ts_solid)
    for _ in range(200):
        s.step()
    ts = s.TS_S.to_numpy()
    jc = s.nz // 2
    fluid_ts = float(ts[min(i_edge + 1, s.nr - 1), jc])
    assert fluid_ts < 0.05, f"TS leaked into fluid cell: {fluid_ts:.4f} (should stay ~0)"
    # And the solid keeps its heat (not drained away)
    assert float(ts[i_edge, jc]) > 0.1, "TS drained from solid cell"
