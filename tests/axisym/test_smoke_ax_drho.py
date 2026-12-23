"""Pytest regression for LBM_ax physics edits (drho source, MRT Guo rho, SLBM tau).

Verifies every SUPPORTED collision (BGK/MRT) x streaming (AB/SLBM) combo stays
finite with periodic mass conservation, and that the drho mass source
(chemistry -> flow coupling) actually injects into density (was dropped before).

The legacy ax "standard" AA pair (even/odd D2Q9 flow + AA D2Q5 scalars) was
REMOVED in: it diverged (this very test recorded "BGK/AA: NaN in v")
and its scalar path was the non-conservative r-ratio one without any cylindrical
closure.  `test_legacy_standard_aa_is_rejected` below pins the removal; the
verified AA implementation is the strict Guo2009 one-field format, whose scalars
run through the AB pipeline (see tests/axisym/strict/test_guo2009_aa_*.py and
tests/axisym/test_ax_aa_scalar_closure.py).
"""
import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL, ForceModel

_NR, _NZ = 20, 12
_F_Z = 2e-5
_VISCO = 0.05

# WIP 决策：ax 仅 AB+BGK 受支持；其余组合（AB+MRT、SLBM、AA）暂停
# 验收，物理腿打 WIP 跳过（拒绝/契约测试保留——守护"不静默降级"约定）。
_WIP = pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")
_COMBOS = [
    pytest.param(COLLISION_MODEL.BGK, STREAMING_MODEL.AB, id="bgk-ab"),
    pytest.param(COLLISION_MODEL.MRT, STREAMING_MODEL.AB, id="mrt-ab", marks=_WIP),
    pytest.param(COLLISION_MODEL.BGK, STREAMING_MODEL.SLBM, id="bgk-slbm", marks=_WIP),
    pytest.param(COLLISION_MODEL.MRT, STREAMING_MODEL.SLBM, id="mrt-slbm", marks=_WIP),
]


def _build(cm, sm):
    s = LBM2DAxialSolver(
        Lx=float(_NR), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
        streaming_model=sm, collision_model=cm,
    )
    s.eos = 0  # INCOMPRESSIBLE
    s.visco = _VISCO
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.ext_f[None] = ti.Vector([0.0, _F_Z, 0.0])
    s.set_rho_unity()
    return s


@pytest.mark.parametrize("cm,sm", _COMBOS)
def test_all_combos_finite_and_mass_conserving(cm, sm):
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = _build(cm, sm)
    for _ in range(20):
        s.step()
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    assert np.all(np.isfinite(rho)), f"{cm.name}/{sm.name}: NaN in rho"
    assert np.all(np.isfinite(v)), f"{cm.name}/{sm.name}: NaN in v"
    assert abs(rho.mean() - 1.0) < 1e-3, f"{cm.name}/{sm.name}: mass drift"
    assert rho.std() < 1e-2, f"{cm.name}/{sm.name}: large density variation"


def test_drho_source_injects_into_density():
    """The strict AB path must consume the chemical gas source (A19, closed).

    History of this pin (both directions are contracts, keep the live one):
    * legacy removal left strict/plain formats *not* reading ``drho``
      at all — the rho injection point lived in the removed legacy
      ``macro_from_G``.  This test then pinned ``delta == 0`` so the gap could
      not be closed silently.
    * A19 (feat/ax-drho-mass-source → develop, default ON since the merge)
      wires ``ab_inject_pyro_mass`` into the strict pipeline, so the contract
      flipped to "the whole ``drho`` arrives in one step".  The detailed gates
      (rejection matrix, OFF leg bit-identity, per-row delivery incl. axis and
      wall, cap bounds) live in ``tests/axisym/test_ax_pyro_mass_source.py``;
      this module only keeps the smoke-level fact that the source is consumed.
    """
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = _build(COLLISION_MODEL.BGK, STREAMING_MODEL.AB)
    for _ in range(5):
        s.step()
    rho_before = s.rho.to_numpy().mean()
    drho = 0.05
    s.drho.fill(drho)
    s.step()
    delta = s.rho.to_numpy().mean() - rho_before
    assert np.all(np.isfinite(s.rho.to_numpy()))
    assert abs(delta - drho) < 0.02, (
        f"strict AB stopped injecting drho (delta={delta:.4f} vs {drho}) — "
        "A19 consumer unwired"
    )


@_WIP
def test_slbm_force_response_is_radially_uniform():
    """A uniform axial body force must not acquire an ``r``-dependent slope.

    SLBM stores physical ``f`` reconstructed from macros, so the Guo momentum
    increment is physical force, not volumetric ``G=r*f``.  The historical
    ``r_local * guo_term`` path made one step's response grow with radius.
    """
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    for cm in (COLLISION_MODEL.BGK, COLLISION_MODEL.MRT):
        def run(force):
            s = LBM2DAxialSolver(
                Lx=7.0, Ly=7.0, nz=8, dx=1.0, dt=1.0,
                streaming_model=STREAMING_MODEL.SLBM, collision_model=cm,
            )
            s.eos = 0
            s.visco = _VISCO
            s.bc = [BC_FLOW.periodic] * 4
            s.rho.fill(1.0)
            s.v.fill(0.0)
            s.v_raw.fill(0.0)
            s.ext_f[None] = ti.Vector([0.0, force, 0.0])
            s.set_rho_unity()
            s.step()
            return s.v_raw.to_numpy()[1:-1, 1:-1, 1]

        uz_force = run(_F_Z)
        uz_zero = run(0.0)
        delta = uz_force - uz_zero
        assert np.all(np.isfinite(delta)), f"{cm.name}: non-finite force response"
        response = np.abs(delta)
        assert float(response.max() / response.min()) < 3.0, (
            f"{cm.name}: uniform force acquired excessive radial amplification "
            f"{float(response.max() / response.min()):.3f}x"
        )


@_WIP
def test_slbm_mrt_density_source_matches_bgk():
    """MRT and BGK must apply an COMPRESSIBLE drho source exactly once."""
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    means = []
    for cm in (COLLISION_MODEL.BGK, COLLISION_MODEL.MRT):
        s = _build(cm, STREAMING_MODEL.SLBM)
        for _ in range(3):
            s.step()
        rho_before = float(s.rho.to_numpy()[1:-1, 1:-1].mean())
        s.drho.fill(0.02)
        s.step()
        rho_after = float(s.rho.to_numpy()[1:-1, 1:-1].mean())
        means.append(rho_after - rho_before)
    assert abs(means[0] - 0.02) < 5e-3
    assert abs(means[1] - means[0]) < 5e-3, (
        f"SLBM MRT drho differs from BGK: BGK={means[0]:.6f}, MRT={means[1]:.6f}"
    )




def test_bgk_force_none_ignores_external_force():
    """ForceModel.NONE must not inject ext_f in the AB flow kernel."""
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = _build(COLLISION_MODEL.BGK, STREAMING_MODEL.AB)
    s.force_term_model = ForceModel.NONE
    s.ext_f[None] = ti.Vector([0.0, 1e-3, 0.0])
    for _ in range(5):
        s.step()
    uz = s.v_raw.to_numpy()[1:-1, 1:-1, 1]
    assert float(np.max(np.abs(uz))) < 1e-6


@_WIP
def test_slbm_mrt_uniform_rest_state():
    """SLBM MRT must preserve a uniform rest state across radial layers."""
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = LBM2DAxialSolver(
        Lx=9.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
        streaming_model=STREAMING_MODEL.SLBM, collision_model=COLLISION_MODEL.MRT,
    )
    s.eos = 0
    s.visco = _VISCO
    s.bc = [BC_FLOW.periodic] * 4
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    s.v_raw.fill((0.0, 0.0, 0.0))
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_rho_unity()
    for _ in range(5):
        s.step()
    rho = s.rho.to_numpy()[1:-1, 1:-1]
    uz = s.v_raw.to_numpy()[1:-1, 1:-1, 1]
    assert np.all(np.isfinite(rho))
    assert float(np.ptp(rho)) < 1e-5
    assert float(np.ptp(uz)) < 1e-5


@_WIP
def test_mrt_force_none_ignores_external_force():
    """ForceModel.NONE must not inject ext_f in the AB MRT flow kernel."""
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = _build(COLLISION_MODEL.MRT, STREAMING_MODEL.AB)
    s.force_term_model = ForceModel.NONE
    s.ext_f[None] = ti.Vector([0.0, 1e-3, 0.0])
    for _ in range(5):
        s.step()
    uz = s.v_raw.to_numpy()[1:-1, 1:-1, 1]
    assert float(np.max(np.abs(uz))) < 1e-6


def test_slbm_mismatched_periodic_faces_are_rejected():
    """SLBM periodic copy requires paired faces, never a silent no-op."""
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = _build(COLLISION_MODEL.BGK, STREAMING_MODEL.SLBM)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.wall]
    with pytest.raises(ValueError, match="SLBM.*paired periodic"):
        s.step()


def test_slbm_wall_velocity_configuration_is_rejected_explicitly():
    """SLBM must not silently pretend to implement moving-wall populations."""
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = _build(COLLISION_MODEL.BGK, STREAMING_MODEL.SLBM)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_v_BC_value(1, [0.0, 0.1, 0.0])
    with pytest.raises(NotImplementedError, match="SLBM.*moving wall"):
        s.step()


def test_slbm_solid_cells_are_rejected_explicitly():
    """SLBM must not silently ignore interior solid geometry."""
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = _build(COLLISION_MODEL.BGK, STREAMING_MODEL.SLBM)
    s.solid[5, 4] = 1.0
    with pytest.raises(NotImplementedError, match="SLBM.*solid"):
        s.step()


def test_slbm_porous_resistance_is_rejected_explicitly():
    """SLBM must not silently ignore configured Darcy resistance."""
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = _build(COLLISION_MODEL.BGK, STREAMING_MODEL.SLBM)
    with pytest.raises(NotImplementedError, match="SLBM.*Darcy"):
        s.set_poro_Darcy(np.ones((s.nr, s.nz), dtype=np.float32), 1.0)


def test_aa_runs_strict_and_the_plain_format_is_gone():
    """AA streaming runs the strict Guo2009 format.

    This used to be a three-way matrix: bare AA = strict, plain+AA rejected by
    the setter's streaming check, and a hand-set ``_plain_flow`` flag caught by
    a step-level backstop.  The plain-f Zhou format was removed, so
    the last two legs have no subject — the setter now refuses the FORMAT
    itself before it can reach a streaming check, which is the stronger
    contract: there is no flag to bypass, because the flag is gone.
    """
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = _build(COLLISION_MODEL.BGK, STREAMING_MODEL.AA)
    s.step()  # strict AA: must run

    s2 = LBM2DAxialSolver(
        Lx=float(_NR), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
        streaming_model=STREAMING_MODEL.AA, collision_model=COLLISION_MODEL.BGK,
    )
    s2.eos = 0
    with pytest.raises(ValueError, match=r"plain-f Zhou \(2008\) flow format was removed"):
        s2.set_plain_flow(True)
    # and there is no attribute left to set behind the setter's back
    assert not hasattr(s2, "_plain_flow")
