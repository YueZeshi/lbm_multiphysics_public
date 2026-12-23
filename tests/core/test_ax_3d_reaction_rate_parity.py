"""门：同一 Arrhenius 反应在 ax 与 3D 上必须给出**同一个消耗分数**。

两份实现都在做解析指数积分 ``consumed = phi*(1 - exp(-k*dt_eff))``：

* 3D 走共享 ``common/_reaction_base.Reactions.update_dS`` (:459)，速率来自温度分箱 LUT
  (``batch_arrhenius`` :280)；
* ax 走自己的 ``LBM_ax/_chemical.ReactionsAxial.update_dS`` (:489)，速率直算
  (``batch_arrhenius`` :378)。

读数层面（``docs/audit/lbm3d_vs_lbm_ax_verdict_zh_2026-11-16.md``）两格式 150 s 转化率差
1.6–2.4×，曾被读成「速率律不一致」。本门把速率律本身钉死：**同一温度、同一库存 ⇒ 逐格同
消耗分数**（分数与浓度单位无关，所以不用对齐 real/lattice 换算），同时产品增益/反应物损失比
必须等于化学计量比。这样「差 2×」就只能来自温度场（dTeq 归因见
``scripts/experiments/ax_vs_3d_pyrolysis_parity.py``），不会再被读成动力学差异。

判据带：两格式都按 f32 累加，实测相对差 ~1e-7；留 1e-4 只吸收 f32 与 LUT 端点的舍入。
"""
import numpy as np
import taichi as ti

from LBM.util.flag import STREAMING_MODEL

# Park R1（木料 -> 焦油）：A=1.08e10, Ea=148 kJ/mol, b=0, dH=+80 kJ/kg（吸热）
PARK_WOOD_TO_TAR = dict(A=1.08e10, Ea=148000.0, b=0.0, Tmin=0.0, deltaH=80000.0)
T_RXN = 900.0          # K，落在 pyro 窗口内且 k*dt 不过饱和
WOOD0 = 0.5            # 固相木料库存（FIX 物种的 S 即浓度）
DT = 1.0e-3            # s，两侧同 dt 才可比分数
CP_S = 1800.0          # J/(kg K)，木料
REL_TOL = 1.0e-4


@ti.kernel
def _probe_3d(lbm: ti.template()):
    for i in ti.grouped(lbm.rho):
        lbm.reactions.update_dS(i)


@ti.kernel
def _probe_ax(lbm: ti.template()):
    for i, j in ti.ndrange(lbm.nr, lbm.nz):
        lbm.reactions.update_dS(i, j)


@ti.kernel
def _probe_2d(lbm: ti.template()):
    for i in ti.grouped(lbm.rho):
        lbm.reactions.update_dS(i)


def _build_3d(t_rxn=T_RXN, solid_fill=0.5):
    from LBM.LBM3D import LBM3DSolver as Solver

    s = Solver(
        X=0.006, Y=0.006, Z=0.006, dx=1.0e-3, dt=DT,
        isThermal=True, isChemical=True, isPoro=True,
    )
    s.visco[None] = 0.01
    s.set_specie("wood", Fix=True, molemass=1.0)
    s.set_specie("tar", Fix=False, molemass=1.0)
    s.set_solid_capacity(CP_S)
    s.add_reaction("wood => tar", **PARK_WOOD_TO_TAR)
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.solid.fill(solid_fill)
    s.rho.fill(1.0)
    s.TS.S.fill((t_rxn - s.TS.v_ref) / s.TS.v_scale)
    s.TF.S.fill((t_rxn - s.TF.v_ref) / s.TF.v_scale)
    names = list(s.specieName)
    s.species[names.index("wood")].S.fill(WOOD0)
    return s, names


def _build_ax(solid_fill=0.0):
    from LBM.LBM_ax import LBM2DAxialSolver as Solver

    s = Solver(
        Lx=6.0, Ly=8.0, nz=8, dx=1.0, dt=DT,
        isThermal=True, isChemical=True, streaming_model=STREAMING_MODEL.AB,
    )
    s.set_specie("wood", FIX=True)
    s.set_specie("tar", FIX=False)
    s.set_solid_capacity(CP_S)
    s.reactions.add_reaction("wood => tar", **PARK_WOOD_TO_TAR)
    s.solid.fill(solid_fill)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.TS_S.fill((T_RXN - s.TS_v_ref) / s.TS_v_scale)
    s.TF_S.fill((T_RXN - s.TF_v_ref) / s.TF_v_scale)
    s.sp_FIX_S[0].fill(WOOD0)
    s.sp_S[0].fill(0.0)
    return s


def _build_2d(solid_fill=0.0):
    """2D 单格 LTNE 夹具：同一格同时存气相与固相（`solid` 只是体积分数）。"""
    from LBM.LBM2D import LBM2DSolver as Solver

    s = Solver(
        X=0.008, Y=0.008, dx=1.0e-3, dt=DT,
        isThermal=True, isChemical=True, isPoro=True,
    )
    s.set_specie("wood", Fix=True, molemass=1.0)
    s.set_specie("tar", Fix=False, molemass=1.0)
    s.set_solid_capacity(CP_S)
    s.add_reaction("wood => tar", **PARK_WOOD_TO_TAR)
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.solid.fill(solid_fill)
    s.rho.fill(1.0)
    s.TS.S.fill((T_RXN - s.TS.v_ref) / s.TS.v_scale)
    s.TF.S.fill((T_RXN - s.TF.v_ref) / s.TF.v_scale)
    names = list(s.specieName)
    s.species[names.index("wood")].S.fill(WOOD0)
    return s, names


def _read(s, field):
    return np.asarray(field.to_numpy(), dtype=np.float64)


def test_ax_and_3d_consume_the_same_fraction():
    s3, names = _build_3d()
    _probe_3d(s3)
    wood3 = float(_read(s3, s3.species[names.index("wood")].S)[2, 2, 2])
    dw3 = float(_read(s3, s3.species[names.index("wood")].dS)[2, 2, 2])
    dtar3 = float(_read(s3, s3.species[names.index("tar")].dS)[2, 2, 2])
    dh3 = float(_read(s3, s3.reactions.dS)[2, 2, 2, len(names)])

    ax = _build_ax()
    _probe_ax(ax)
    wood_ax = float(_read(ax, ax.sp_FIX_S[0])[2, 3])
    dw_ax = float(_read(ax, ax.sp_FIX_dS[0])[2, 3])
    dtar_ax = float(_read(ax, ax.sp_dS[0])[2, 3])

    assert wood3 > 0.0 and wood_ax > 0.0, "库存为零：腿没在测东西"
    f3 = -dw3 / wood3
    fax = -dw_ax / wood_ax
    assert f3 > 1.0e-3, f"3D 消耗分数 {f3:.3e} 太小，判据不可分辨"
    assert abs(f3 - fax) <= REL_TOL * f3, (
        f"ax 与 3D 的每步消耗分数不一致：3D={f3:.9e} ax={fax:.9e} "
        f"相对差={abs(f3 - fax) / f3:.3e}（判据 {REL_TOL:.0e}）"
    )
    # 化学计量：tar 增益 / wood 损失 = 1:1（同一 formula）
    r3 = dtar3 / -dw3
    rax = dtar_ax / -dw_ax
    assert abs(r3 - 1.0) < 1.0e-5 and abs(rax - 1.0) < 1.0e-5, (
        f"化学计量比不为一：3D={r3:.9f} ax={rax:.9f}"
    )
    # 吸热反应 dH = deltaH*consumed（J/m3），3D 侧 dH 在反应向量末位
    target = PARK_WOOD_TO_TAR["deltaH"]
    per_kg = dh3 / -dw3
    assert abs(per_kg - target) <= 1.0e-3 * abs(target), (
        f"3D 反应热口径 {per_kg:.3f} J/kg != deltaH {target:.1f}"
    )
    print(f"fraction 3D={f3:.9e} ax={fax:.9e} rel={abs(f3 - fax) / f3:.3e} "
          f"tar/wood 3D={r3:.9f} ax={rax:.9f} dH/kg={per_kg:.1f}")



def test_pure_solid_cell_does_not_react():
    """B2：纯固格（solid==1）两格式都不得反应。

    那种格子没有气相碰撞相：3D 若照反应（2026-11-18 之前的实现），写出的气相 dS 无人
    消费、固相库存却照样减少 ⇒ 质量凭空消失；ax 的 is_bnd 一直排除 solid>=1。本腿把
    「两格式在纯固格都写零源」钉住（读数：修复前 3D=0.8656 ax=0，修复后两侧 0）。
    """
    s3, names = _build_3d(solid_fill=1.0)
    _probe_3d(s3)
    wood3 = float(_read(s3, s3.species[names.index("wood")].S)[2, 2, 2])
    f3 = -float(_read(s3, s3.species[names.index("wood")].dS)[2, 2, 2]) / wood3

    ax = _build_ax(solid_fill=1.0)
    _probe_ax(ax)
    wood_ax = float(_read(ax, ax.sp_FIX_S[0])[2, 3])
    fax = -float(_read(ax, ax.sp_FIX_dS[0])[2, 3]) / wood_ax

    assert wood3 > 0.0 and wood_ax > 0.0, "库存为零：腿没在测东西（应装 0.5）"
    assert abs(f3) <= 1e-12 and abs(fax) <= 1e-12, (
        f"纯固格仍在反应：3D={f3:.6e} ax={fax:.6e}（两列都应为 0）"
    )
    print(f"pure solid: fraction 3D={f3:.3e} ax={fax:.3e}")


def test_2d_pure_solid_cell_still_reacts_by_design():
    """B2 的 2D 对照腿（特征化，非回归目标）：2D 在 `solid==1` 格**照常**反应。

    2D 是「单格 LTNE」：每个格同时存气相与固相（`solid` 只是体积分数），所以
    `solid==1` 的格照样有气相碰撞相去消费反应源，反应热也写回同一格的 `TF.dS`/`TS.dS`
    （`LBM2D/_step_sources.py:684-704` 的门是 `solid>0 and rhos>tol`，**含** `solid==1`）。
    这与 3D/ax 的「纯固格没有气相通道」不是同一模型，因此 3D 的 `skip_pure_solid`
    开关在 2D 保持 `False`，本腿把当前行为钉住：2D 若哪天也改成跳过，这条会红，
    提醒按 R86 翻极性并补 2D 的质量守恒论证。
    """
    s2, names = _build_2d(solid_fill=1.0)
    _probe_2d(s2)
    # 2D 的字段形状带尾随单例（nx, ny, 1），与 3D 的 (nx, ny, nz) 同构
    wood2 = float(_read(s2, s2.species[names.index("wood")].S)[3, 3, 0])
    dwood2 = float(_read(s2, s2.species[names.index("wood")].dS)[3, 3, 0])
    f2 = -dwood2 / wood2
    assert wood2 > 0.0, "库存为零：腿没在测东西"
    assert f2 > 1.0e-3, (
        f"2D 纯固格没有反应（fraction {f2:.3e}）：2D 的 LTNE 模型变了？"
        "按 R86 翻极性并补质量守恒论证，不要静默改成跳过"
    )
    # 与 3D 同一共享 update_dS ⇒ 未触发 skip 支路时分数应一致（同 T、同库存、同 dt）
    s3, names3 = _build_3d(solid_fill=0.0)
    _probe_3d(s3)
    f3 = -float(_read(s3, s3.species[names3.index("wood")].dS)[2, 2, 2]) / WOOD0
    assert abs(f2 - f3) <= REL_TOL * f3, (
        f"2D 与 3D 的纯气相格消耗分数不一致：2D={f2:.9e} 3D={f3:.9e}"
    )
    print(f"2d pure solid: fraction 2D={f2:.9e} 3D(gas cell)={f3:.9e}")


# B3：两条共享同一反应物的支路。3D 走竞争组联合积分（K=Σk、按 k_r/K 分配），
# ax 逐支积分后靠稀缺因子裁剪；两者的差 = O(k·dt)，所以「k·dt 小时必须一致」是
# 可判定的，而不是「两格式本来就不同」。
COMP_R1 = dict(A=1.08e10, Ea=148000.0, b=0.0, Tmin=0.0, deltaH=80000.0)
COMP_R2 = dict(A=1.08e10, Ea=148000.0, b=0.0, Tmin=0.0, deltaH=40000.0)
T_COMP_SMALL = 700.0   # K，k(700)≈0.10 /s ⇒ k*dt(1e-3)≈1.0e-4（park6 量级）
T_COMP_LARGE = 900.0   # K，k*dt≈2.8e-2 ⇒ 两格式应该开始分叉（对照腿）


def _build_3d_two(t_rxn):
    from LBM.LBM3D import LBM3DSolver as Solver

    s = Solver(
        X=0.006, Y=0.006, Z=0.006, dx=1.0e-3, dt=DT,
        isThermal=True, isChemical=True, isPoro=True,
    )
    s.visco[None] = 0.01
    s.set_specie("wood", Fix=True, molemass=1.0)
    s.set_specie("tar", Fix=False, molemass=1.0)
    s.set_specie("syngas", Fix=False, molemass=1.0)
    s.set_solid_capacity(CP_S)
    s.add_reaction("wood => tar", **COMP_R1)
    s.add_reaction("wood => syngas", **COMP_R2)
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.solid.fill(0.5)
    s.rho.fill(1.0)
    s.TS.S.fill((t_rxn - s.TS.v_ref) / s.TS.v_scale)
    s.TF.S.fill((t_rxn - s.TF.v_ref) / s.TF.v_scale)
    names = list(s.specieName)
    s.species[names.index("wood")].S.fill(WOOD0)
    return s, names


def _build_ax_two(t_rxn):
    from LBM.LBM_ax import LBM2DAxialSolver as Solver

    s = Solver(
        Lx=6.0, Ly=8.0, nz=8, dx=1.0, dt=DT,
        isThermal=True, isChemical=True, streaming_model=STREAMING_MODEL.AB,
    )
    s.set_specie("wood", FIX=True)
    s.set_specie("tar", FIX=False)
    s.set_specie("syngas", FIX=False)
    s.set_solid_capacity(CP_S)
    s.reactions.add_reaction("wood => tar", **COMP_R1)
    s.reactions.add_reaction("wood => syngas", **COMP_R2)
    s.solid.fill(0.5)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.TS_S.fill((t_rxn - s.TS_v_ref) / s.TS_v_scale)
    s.TF_S.fill((t_rxn - s.TF_v_ref) / s.TF_v_scale)
    s.sp_FIX_S[0].fill(WOOD0)
    s.sp_S[0].fill(0.0)
    s.sp_S[1].fill(0.0)
    return s


def _competition_fractions(t_rxn):
    s3, names = _build_3d_two(t_rxn)
    _probe_3d(s3)
    f3 = -float(_read(s3, s3.species[names.index("wood")].dS)[2, 2, 2]) / WOOD0
    ax = _build_ax_two(t_rxn)
    _probe_ax(ax)
    fax = -float(_read(ax, ax.sp_FIX_dS[0])[2, 3]) / WOOD0
    return f3, fax


def test_competition_branches_agree_while_k_dt_is_small():
    """B3 的定量边界：`k·dt` 小时，竞争组的联合积分与 ax 的逐支+稀缺裁剪必须重合。

    两条共享 `wood` 的同 `Ea` 支路，`T=700 K` ⇒ `k(700)≈0.10 /s`、`dt=1e-3` ⇒ `k·dt≈1e-4`，
    这与 park6 六温度腿的实际量级同阶（150 s 腿的 `k·dt ≲ 2e-6`）。判据 1e-3 远大于
    `O(k·dt)`，所以「一致」不是靠容差蒙过去的；下方对照腿再证这个差确实随 `k·dt` 长大。
    """
    f3, fax = _competition_fractions(T_COMP_SMALL)
    assert f3 > 1.0e-6 and fax > 1.0e-6, "两支路都没消耗：腿没在测东西"
    rel = abs(f3 - fax) / f3
    assert rel <= 1.0e-3, (
        f"k·dt≈1e-4 时两格式仍差 {rel:.3e}：3D={f3:.9e} ax={fax:.9e}（判据 1e-3）"
    )
    print(f"competition small k*dt: 3D={f3:.9e} ax={fax:.9e} rel={rel:.3e}")


def test_competition_gap_grows_with_k_dt():
    """B3 的活性腿（R70）：把温度抬到 900 K（`k·dt` 涨 ~280 倍）后，差必须**变大**。

    若这条不红，上面那条「小 `k·dt` 一致」就可能只是两个常量相等，而不是边界成立。
    """
    f_small_3, f_small_ax = _competition_fractions(T_COMP_SMALL)
    rel_small = abs(f_small_3 - f_small_ax) / f_small_3
    f_large_3, f_large_ax = _competition_fractions(T_COMP_LARGE)
    rel_large = abs(f_large_3 - f_large_ax) / f_large_3
    assert rel_large > 10.0 * rel_small, (
        f"k·dt 涨 280 倍后相对差只从 {rel_small:.3e} 变到 {rel_large:.3e}："
        "探针没读到竞争机制（3D 竞争组或 ax 稀缺裁剪有一侧没生效）"
    )
    print(f"competition gap: rel(k*dt~1e-4)={rel_small:.3e} rel(k*dt~2.8e-2)={rel_large:.3e} "
          f"3D={f_large_3:.6f} ax={f_large_ax:.6f}")


def test_probe_is_sensitive_to_the_arrhenius_temperature():
    """活性腿（R70）：把反应温度抬 5 K，消耗分数必须按 Arrhenius 变。

    否则「两格式分数相同」可能只是两侧都在比一个常量（探针没读到温度）。期望比值
    ``exp(-Ea/R*(1/905 - 1/900)) = 1.115``；f32 与小 k*dt 会吃掉一点，取 1.05–1.20 带。
    """
    s3, names = _build_3d()
    _probe_3d(s3)
    f900 = -float(_read(s3, s3.species[names.index("wood")].dS)[2, 2, 2]) / WOOD0

    hot, hnames = _build_3d(t_rxn=T_RXN + 5.0)
    _probe_3d(hot)
    f905 = -float(_read(hot, hot.species[hnames.index("wood")].dS)[2, 2, 2]) / WOOD0

    ratio = f905 / f900
    assert 1.05 < ratio < 1.20, (
        f"T +5 K 只让消耗分数变 {ratio:.4f} 倍：探针没读到温度（预期 1.115）"
    )
    print(f"activity: f(900)={f900:.6e} f(905)={f905:.6e} ratio={ratio:.4f}")

# ---- B4 / B6：多反应物非基元式（审计 2026-11-18）--------------------------------
# 仓里如实的多反应物式是 biomass_gasifier_{2d,ax}.yaml 的「2 char + 1.0 H2O」与
# 「2 wood + 1.25 O2」。ax 的 legacy 支路一直按 Π[S]^ν 折速率（_chemical.py:596-608），
# 消耗量按 ν/ν_first 分摊；共享 2D/3D 实现原来只折首反应物（假一级）、ds 少除一个
# ν_first、反应热再少乘/多乘 ν_first（B6）。
MULTI_EQ = "2 wood + 1.0 O2 => 0.5 ash + 1.75 CO"
MULTI_RXN = dict(A=1.0e7, Ea=60000.0, b=0.0, Tmin=0.0, deltaH=80000.0)
WOOD_M = 0.5     # kg/m3，首反应物（FIX 固相）
O2_M = 0.2       # kg/m3，第二反应物（气相）
AX_PROBE_I = 1   # ax 径向格：r = (i+0.5)*dx = 1.5，用来把 kg/m3 折算成 Σg_comp
AX_PROBE_J = 3


def _rxn_params(dh=None):
    p = dict(MULTI_RXN)
    if dh is not None:
        p["deltaH"] = dh
    return p


def _build_3d_multi(o2_conc=O2_M, dh=None):
    from LBM.LBM3D import LBM3DSolver as Solver

    s = Solver(
        X=0.006, Y=0.006, Z=0.006, dx=1.0e-3, dt=DT,
        isThermal=True, isChemical=True, isPoro=True,
    )
    s.visco[None] = 0.01
    s.set_specie("wood", Fix=True, molemass=1.0, is_solid=True)
    s.set_specie("O2", Fix=False, molemass=1.0)
    s.set_specie("CO", Fix=False, molemass=1.0)
    s.set_specie("ash", Fix=True, molemass=1.0, is_solid=True)
    s.set_solid_capacity(CP_S)
    s.add_reaction(MULTI_EQ, **_rxn_params(dh))
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.solid.fill(0.5)
    # rhos 是 porosityEvolution 的产物；没开演化时它是 0，反应热的分母会被 tol 地板放大
    # ~1e8 倍（B6 热腿必须显式给值，否则测的是地板不是热）。
    s.rhos.fill(0.5)
    s.rho.fill(1.0)
    s.TS.S.fill((T_RXN - s.TS.v_ref) / s.TS.v_scale)
    s.TF.S.fill((T_RXN - s.TF.v_ref) / s.TF.v_scale)
    names = list(s.specieName)
    s.species[names.index("wood")].S.fill(WOOD_M)
    # 3D 的 use_raw_S=True：非 FIX 物种的绝对浓度在 raw_S（S 是 Yall 归一化分数）
    s.species[names.index("O2")].S.fill(o2_conc)
    s.species[names.index("O2")].raw_S.fill(o2_conc)
    return s, names


def _build_ax_multi(o2_conc=O2_M, dh=None):
    from LBM.LBM_ax import LBM2DAxialSolver as Solver

    s = Solver(
        Lx=6.0, Ly=8.0, nz=8, dx=1.0, dt=DT,
        isThermal=True, isChemical=True, streaming_model=STREAMING_MODEL.AB,
    )
    s.set_specie("wood", FIX=True, is_solid=True)
    s.set_specie("O2", FIX=False)
    s.set_specie("CO", FIX=False)
    s.set_specie("ash", FIX=True, is_solid=True)
    s.set_solid_capacity(CP_S)
    s.reactions.add_reaction(MULTI_EQ, **_rxn_params(dh))
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.solid.fill(0.5)
    s.rhos.fill(0.5)  # 同 3D：没开 porosityEvolution 时 rhos=0，热分母会落 tol 地板
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.TS_S.fill((T_RXN - s.TS_v_ref) / s.TS_v_scale)
    s.TF_S.fill((T_RXN - s.TF_v_ref) / s.TF_v_scale)
    s.sp_FIX_S[0].fill(WOOD_M)
    # ax 的非 FIX 浓度读 Σg_comp / r_field：把 kg/m3 折算回分布和
    r_cell = (AX_PROBE_I + 0.5) * float(s.dx)
    for q in range(5):
        s.sp_g_comp[0][q].fill(o2_conc * r_cell / 5.0)
    s.sp_S[0].fill(o2_conc)
    return s


def _multi_readings_3d(o2_conc=O2_M):
    s, names = _build_3d_multi(o2_conc)
    _probe_3d(s)
    cell = (2, 2, 2)
    d = {n: float(_read(s, s.species[names.index(n)].dS)[cell]) for n in ("wood", "O2", "CO", "ash")}
    d["dH"] = float(_read(s, s.reactions.dS)[cell[0], cell[1], cell[2], len(names)])
    d["stock"] = float(_read(s, s.species[names.index("wood")].S)[cell])
    return d


def _multi_readings_ax(o2_conc=O2_M):
    s = _build_ax_multi(o2_conc)
    _probe_ax(s)
    idx = (AX_PROBE_I, AX_PROBE_J)
    return {
        "wood": float(_read(s, s.sp_FIX_dS[0])[idx]),
        "ash": float(_read(s, s.sp_FIX_dS[1])[idx]),
        "O2": float(_read(s, s.sp_dS[0])[idx]),
        "CO": float(_read(s, s.sp_dS[1])[idx]),
        "stock": float(_read(s, s.sp_FIX_S[0])[idx]),
    }


def test_multi_reactant_stoichiometry_and_heat_match_ax():
    """B4/B6：非基元多反应物式在两格式上必须给出同一消耗分数与同一化学计量。

    四条牙：(1) 每步消耗分数一致；(2) ds_O2/ds_wood = 1.0/2；(3) ds_CO/(-ds_wood) = 1.75/2、
    ds_ash/(-ds_wood) = 0.5/2；(4) dH/(-ds_wood) = deltaH（B6：ax 曾多乘 first_coef）。
    """
    d3 = _multi_readings_3d()
    dax = _multi_readings_ax()
    f3 = -d3["wood"] / d3["stock"]
    fax = -dax["wood"] / dax["stock"]
    assert f3 > 1.0e-3 and fax > 1.0e-3, "两侧都没消耗：腿没在测东西"
    rel = abs(f3 - fax) / f3
    assert rel <= 1.0e-2, (
        "多反应物式消耗分数不一致：3D=%.9e ax=%.9e rel=%.3e" % (f3, fax, rel)
    )
    for tag, d in (("3D", d3), ("ax", dax)):
        r_o2 = d["O2"] / d["wood"]
        r_co = d["CO"] / -d["wood"]
        r_ash = d["ash"] / -d["wood"]
        assert abs(r_o2 - 0.5) < 1e-4, "%s: O2/wood=%.6f != 1.0/2" % (tag, r_o2)
        assert abs(r_co - 0.875) < 1e-4, "%s: CO/wood=%.6f != 1.75/2" % (tag, r_co)
        assert abs(r_ash - 0.25) < 1e-4, "%s: ash/wood=%.6f != 0.5/2" % (tag, r_ash)
    per_kg_3 = d3["dH"] / -d3["wood"]
    target = MULTI_RXN["deltaH"]
    assert abs(per_kg_3 - target) <= 1e-3 * target, (
        "3D 反应热 %.3f J/kg != deltaH %.1f" % (per_kg_3, target)
    )
    print("multi-reactant: fraction 3D=%.9e ax=%.9e rel=%.3e dH/kg 3D=%.3f"
          % (f3, fax, rel, per_kg_3))


def test_multi_reactant_rate_sees_the_other_reactant():
    """B4 的活性腿（R70）：第二反应物浓度翻倍，消耗分数必须变。

    共享实现原来只折首反应物 ⇒ 第二反应物对速率没有任何影响（两臂完全相同）。
    `k·dt ≈ 0.33` 时 f(2c)/f(c) ≈ 1.7，判据 > 1.3；两格式都必须满足且彼此一致。
    """
    ratios = {}
    for tag, read in (("3D", _multi_readings_3d), ("ax", _multi_readings_ax)):
        lo = read(O2_M)
        hi = read(2.0 * O2_M)
        flo = -lo["wood"] / lo["stock"]
        fhi = -hi["wood"] / hi["stock"]
        ratios[tag] = fhi / flo
        assert fhi / flo > 1.3, (
            "%s: 第二反应物翻倍只让消耗分数变 %.4f 倍 ⇒ 速率没看到它（lo=%.6e hi=%.6e）"
            % (tag, fhi / flo, flo, fhi)
        )
    assert abs(ratios["3D"] - ratios["ax"]) <= 1e-2 * ratios["3D"], (
        "两格式对第二反应物的敏感度不一致：3D=%.6f ax=%.6f"
        % (ratios["3D"], ratios["ax"])
    )
    print("multi-reactant activity: f(2c)/f(c) 3D=%.6f ax=%.6f"
          % (ratios["3D"], ratios["ax"]))

def _heat_signal_3d(dh):
    s, _names = _build_3d_multi(dh=dh)
    _probe_3d(s)
    return float(_read(s, s.TS.dS)[2, 2, 2])


def _heat_signal_ax(dh):
    s = _build_ax_multi(dh=dh)
    _probe_ax(s)
    return float(_read(s, s.TS_dS)[AX_PROBE_I, AX_PROBE_J])


def test_multi_reactant_heat_raises_solid_temperature_like_ax():
    """B6 的活性腿：同一 deltaH、同一消耗量 ⇒ 固相吸走的温度必须相同（ax 曾多乘 ν_first）。"""
    # deltaH > 0 是吸热（R26：负值=放热）⇒ 固相被反应吸走温度，比较幅度。
    # 用「deltaH 开/关」两次探针之差隔离反应热（同一格、同一消耗量），避开温升在
    # 6³ 盒里的扩散/边界影响。
    pair = {}
    for tag, sig in (("3D", _heat_signal_3d), ("ax", _heat_signal_ax)):
        hot = sig(MULTI_RXN["deltaH"])
        cold = sig(0.0)
        pair[tag] = abs(hot - cold)
    assert pair["3D"] > 0.0 and pair["ax"] > 0.0, ("反应热没进 TS.dS：%r" % (pair,))
    rel = abs(pair["3D"] - pair["ax"]) / pair["3D"]
    assert rel <= 0.02, (
        "3D 反应热信号 %.6e vs ax %.6e（相对差 %.3e）：反应热口径不一致"
        % (pair["3D"], pair["ax"], rel)
    )
    print("multi-reactant heat: dTS.dS 3D=%.6e ax=%.6e rel=%.3e"
          % (pair["3D"], pair["ax"], rel))
