"""门：固相 MIXTURE 热容的质量加权平均必须是 Σcp_k·S_k / ΣS_k（审计 B5）。

3D 的 ``solid_capacity_m``（``common/_thermal_base.py``）原来把分子写成「所有 FIX 物种的
cp·S 之和」，分母却用 ``rhos``（= porosityEvolution 维护的 Σ is_solid FIX S，
``common/_evolution_udf.py:230-243``）。未开演化、或存在非固体 FIX 物种时两者不同源，
平均就被静默缩放；没开演化时 ``max(rhos, tol)`` 甚至把 cp 放大 8 个量级。ax 的
``fix_mass_weighted``（``LBM_ax/_collision.py:143-156``）一直是 Σcp·S/ΣS 且只统计
``sp_fix_is_solid``。本门钉三件事：

1. 同一配比下 3D 与 ax 的 cp 相同；
2. 非固体 FIX 物种（这里是 ``imposed``）**不**计入固相平均（两格式一致排除）；
3. 活性腿：改配比后 cp 必须按质量加权变到新解析值（证明不是比两个常量）。
"""
import taichi as ti

from LBM.LBM_ax._collision import solid_capacity_model
from LBM.util.flag import STREAMING_MODEL

CP_WOOD = 2000.0   # J/(kg K)
CP_ASH = 800.0     # J/(kg K)
CP_IMPOSED = 9999.0  # 非固体 FIX 物种：绝不能进固相平均
T_SOLID = 900.0
DX = 1.0e-3
DT = 1.0e-3
AX_I, AX_J = 2, 3


@ti.kernel
def _cp_3d(lbm: ti.template(), out: ti.template()):
    for i in ti.grouped(lbm.rho):
        out[None] = lbm.TS.capacity_m(i)


@ti.kernel
def _cp_ax(lbm: ti.template(), out: ti.template(), i0: ti.i32, j0: ti.i32):
    out[None] = solid_capacity_model(
        lbm, lbm.TS_v_ref + lbm.TS_S[i0, j0] * lbm.TS_v_scale, i0, j0
    )


def _build_3d(wood, ash, imposed):
    from LBM.LBM3D import LBM3DSolver as Solver

    s = Solver(
        X=0.006, Y=0.006, Z=0.006, dx=DX, dt=DT,
        isThermal=True, isChemical=True, isPoro=True,
    )
    s.set_specie("wood", Fix=True, molemass=1.0, is_solid=True)
    s.set_specie("ash", Fix=True, molemass=1.0, is_solid=True)
    s.set_specie("imposed", Fix=True, molemass=1.0)  # FIX 但非固体
    s.set_solid_capacity_mixture()
    s.set_solid_cp_species({"wood": CP_WOOD, "ash": CP_ASH, "imposed": CP_IMPOSED})
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.TS.S.fill((T_SOLID - s.TS.v_ref) / s.TS.v_scale)
    s.TF.S.fill((T_SOLID - s.TF.v_ref) / s.TF.v_scale)
    names = list(s.specieName)
    s.species[names.index("wood")].S.fill(wood)
    s.species[names.index("ash")].S.fill(ash)
    s.species[names.index("imposed")].S.fill(imposed)
    s.rhos.fill(1.0)  # 旧实现的分母：与 ΣS_solid 不同源
    out = ti.field(float, shape=())
    _cp_3d(s, out)
    return float(out[None]), names


def _build_ax(wood, ash, imposed):
    from LBM.LBM_ax import LBM2DAxialSolver as Solver

    s = Solver(
        Lx=6.0, Ly=8.0, nz=8, dx=0.1, dt=DT,
        isThermal=True, isChemical=True, streaming_model=STREAMING_MODEL.AB,
    )
    s.set_specie("wood", FIX=True, is_solid=True)
    s.set_specie("ash", FIX=True, is_solid=True)
    s.set_specie("imposed", FIX=True)
    s.set_solid_capacity_mixture()
    s.set_solid_cp_species({"wood": CP_WOOD, "ash": CP_ASH, "imposed": CP_IMPOSED})
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.TS_S.fill((T_SOLID - s.TS_v_ref) / s.TS_v_scale)
    s.TF_S.fill((T_SOLID - s.TF_v_ref) / s.TF_v_scale)
    # FIX 次序 = 声明次序：wood / ash / imposed
    s.sp_FIX_S[0].fill(wood)
    s.sp_FIX_S[1].fill(ash)
    s.sp_FIX_S[2].fill(imposed)
    s.rhos.fill(1.0)
    out = ti.field(float, shape=())
    _cp_ax(s, out, AX_I, AX_J)
    return float(out[None])


def test_solid_mixture_capacity_is_mass_weighted_on_both_formats():
    """3D 与 ax 的固相 MIXTURE cp 必须是同一质量加权平均，且排除非固体 FIX 物种。"""
    wood, ash, imposed = 0.6, 0.4, 0.5
    expected = (CP_WOOD * wood + CP_ASH * ash) / (wood + ash)
    cp3, _ = _build_3d(wood, ash, imposed)
    cp_ax = _build_ax(wood, ash, imposed)
    assert expected > 0.0
    assert abs(cp3 - expected) <= 1e-4 * expected, (
        "3D 固相 cp=%.6f != 质量加权解析值 %.6f（旧实现会把非固体 FIX 的 cp 算进来"
        "并除以 rhos）" % (cp3, expected)
    )
    assert abs(cp_ax - expected) <= 1e-4 * expected, (
        "ax 固相 cp=%.6f != %.6f" % (cp_ax, expected)
    )
    old_3d = CP_WOOD * wood + CP_ASH * ash + CP_IMPOSED * imposed
    assert abs(cp3 - old_3d) > 0.5 * old_3d, (
        "3D cp %.6f 与旧口径 %.6f 几乎相同：腿没读到修复（非固体 FIX 仍被计入？）"
        % (cp3, old_3d)
    )
    print("solid mixture cp: expected=%.3f 3D=%.3f ax=%.3f (old-3d-formula=%.3f)"
          % (expected, cp3, cp_ax, old_3d))


def test_solid_mixture_capacity_follows_the_composition():
    """活性腿（R70）：改配比后 cp 必须跟着质量加权动，否则前一条只是比常量。"""
    cases = [(0.6, 0.4), (0.2, 0.8)]
    got = []
    for wood, ash in cases:
        expected = (CP_WOOD * wood + CP_ASH * ash) / (wood + ash)
        cp3, _ = _build_3d(wood, ash, 0.5)
        cp_ax = _build_ax(wood, ash, 0.5)
        assert abs(cp3 - expected) <= 1e-4 * expected, (
            "3D cp=%.3f != %.3f（wood=%.2f ash=%.2f）" % (cp3, expected, wood, ash)
        )
        got.append((expected, cp3, cp_ax))
    assert abs(got[0][0] - got[1][0]) > 100.0, "两个配比的解析 cp 太接近：腿没分辨力"
    for fmt, idx in (("3D", 1), ("ax", 2)):
        moved = got[0][idx] - got[1][idx]
        want = got[0][0] - got[1][0]
        assert abs(moved - want) <= 1e-3 * abs(want), (
            "%s cp 只从 %.3f 变到 %.3f（解析 %.3f→%.3f）：质量加权没生效"
            % (fmt, got[0][idx], got[1][idx], got[0][0], got[1][0])
        )
    print("solid mixture cp composition: 3D %.3f->%.3f ax %.3f->%.3f"
          % (got[0][1], got[1][1], got[0][2], got[1][2]))
