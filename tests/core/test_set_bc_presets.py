"""test_set_bc_presets.py — set_BC 预设分派表行为锁定测试 (审计 R12)。

背景: LBM2D/LBM3D 的 set_BC 曾是六段重复 if 链 (CC 36/32)。R12 将
v/rho/TF/TS 预设集中到 SharedIOMixin._FLOW_BC_PRESETS + _apply_flow_bc_preset,
两维度 set_BC 变为薄分派器。本测试锁定:

1. 六种 BC_FLOW 在 2D/3D 上产生的 bc/bc_v/bc_rho/TF.BC/TS.BC 与预期表一致;
2. periodic 不在预设表内, v/rho/TF/TS 保持原值 (与旧 if 链一致);
3. 2D inlet 联动 species BC (mobile 物种 fixedValue), inlet_flow 不联动,
   3D 完全不联动 — 保留 legacy 不对称。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.flow, pytest.mark.regression]

# bc_flow -> (bc_v, bc_rho, TF.BC, TS.BC)
_EXPECTED = {
    BC_FLOW.inlet: (BC.fixedValue, BC.zeroGradient, BC.fixedValue, BC.zeroGradient),
    BC_FLOW.outlet: (BC.zeroGradient, BC.fixedValue, BC.zeroGradient, BC.zeroGradient),
    BC_FLOW.symmetric: (BC.zeroGradient, BC.zeroGradient, BC.zeroGradient, BC.zeroGradient),
    BC_FLOW.wall: (BC.fixedValue, BC.zeroGradient, BC.zeroGradient, BC.zeroGradient),
    BC_FLOW.inlet_flow: (BC.fixedValue, BC.zeroGradient, BC.fixedValue, BC.zeroGradient),
    BC_FLOW.outlet_convective: (BC.convective, BC.convective, BC.convective, BC.convective),
}


def _solver_kw(name):
    return dict(
        X=0.004, Y=0.004, Z=0.004, dx=0.001, dt=1e-4,
        name=name, isThermal=True, isChemical=False, isPoro=False,
        isRadiation=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )


@pytest.fixture(scope="module")
def pair():
    lb2d = LBM2DSolver(**_solver_kw("bcp2d"))
    lb2d.init_simulation()
    lb3d = LBM3DSolver(**_solver_kw("bcp3d"))
    lb3d.init_simulation()
    return lb2d, lb3d


@pytest.mark.parametrize("bc", sorted(_EXPECTED, key=int))
def test_preset_dispatch_matches_expected(pair, bc):
    lb2d, lb3d = pair
    for lb, face in ((lb2d, 1), (lb3d, 3)):
        lb.set_BC(face, bc)
        v_bc, rho_bc, tf_bc, ts_bc = _EXPECTED[bc]
        assert int(lb.bc[face]) == int(bc)
        assert int(lb.bc_v[face]) == int(v_bc)
        assert int(lb.bc_rho[face]) == int(rho_bc)
        assert int(lb.TF.BC[face]) == int(tf_bc)
        assert int(lb.TS.BC[face]) == int(ts_bc)


def test_periodic_leaves_preset_arrays_untouched(pair):
    lb2d, lb3d = pair
    for lb, face in ((lb2d, 2), (lb3d, 4)):
        lb.set_BC(face, BC_FLOW.outlet)  # known preset
        lb.set_BC(face, BC_FLOW.periodic)  # not in table
        assert int(lb.bc[face]) == int(BC_FLOW.periodic)
        # v/rho/TF/TS keep the outlet preset values
        assert int(lb.bc_v[face]) == int(BC.zeroGradient)
        assert int(lb.bc_rho[face]) == int(BC.fixedValue)
        assert int(lb.TF.BC[face]) == int(BC.zeroGradient)
        assert int(lb.TS.BC[face]) == int(BC.zeroGradient)


def test_wall_and_periodic_flags(pair):
    lb2d, lb3d = pair
    lb2d.set_BC(0, BC_FLOW.wall)
    lb2d.set_BC(1, BC_FLOW.outlet)
    assert int(lb2d._wall_flag[0]) == 1
    assert int(lb2d._wall_flag[1]) == 0
    lb3d.set_BC(5, BC_FLOW.periodic)
    lb3d.set_BC(0, BC_FLOW.wall)
    assert int(lb3d._face_periodic[5]) == 1
    assert int(lb3d._face_periodic[0]) == 0


def _fake_species():
    return SimpleNamespace(fix=False, isInert=False, BC=[None] * 6)


def test_species_coupling_2d_inlet_only(pair):
    lb2d, lb3d = pair
    mobile, fixed, inert = _fake_species(), _fake_species(), _fake_species()
    fixed.fix = True
    inert.isInert = True
    lb2d.species = [mobile, fixed, inert]
    lb2d.set_BC(3, BC_FLOW.inlet)
    assert mobile.BC[3] == BC.fixedValue
    assert fixed.BC[3] is None
    assert inert.BC[3] is None

    mobile2 = _fake_species()
    lb2d.species = [mobile2]
    lb2d.set_BC(3, BC_FLOW.inlet_flow)  # legacy: inlet_flow does not couple
    assert mobile2.BC[3] is None

    mobile3 = _fake_species()
    lb3d.species = [mobile3]
    lb3d.set_BC(2, BC_FLOW.inlet)  # legacy: 3D does not couple species
    assert mobile3.BC[2] is None
