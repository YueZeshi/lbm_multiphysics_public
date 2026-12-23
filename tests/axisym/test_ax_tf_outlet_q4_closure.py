"""TF zeroGradient 出口面的 q4 入流槽闭合 —— 现在是**唯一**的面闭合。

缺陷机理（h300 生产腿实测 + checkpoint 直接测量，AGENTS 条目）：
directed-open z 面（flow BC = outlet / outlet_pressure / outlet_convective /
inlet* / pressure_inlet）上的 TF zeroGradient 面，在「整列 u=0 重播种」下
「从域外到达」的入流槽（z-max 是 q4）没有任何写入者：

  - ``sync_scalar_g_at_boundary`` 的历史重播把 zeroGradient 标量面映射成
    ``periodic`` ⇒ no-op；
  - 流送侧 open_z 放行出流种群离开域内，但没人重建入流槽；
  - ``swap_scalar_G`` 是整槽覆盖拷贝 ⇒ ``TF_g_4[..., nz-1] == 0.0`` 逐位精确。

出口列宏观恢复 φ = ΣH/r 每步丢 1/6 平衡当量 ⇒ 恒定冷汇，向域内传播冻结的
指数低温带（生产 DX=1e-3 时 ~25 mm）：h300 出口面实测 350 K（场值 ~688 K），
t=60 s（热解前）与 t=400 s（tar ×100）剖面逐位不动——排除物理羽流。壁邻列
被右壁 fixedValue 重播种（覆盖全部 5 槽）救回，故只有壁角是热的。

2026-11-15：这条闭合不再是 ``flowProperties.openZScalarBC`` 开出来的选项。开关
在 279 个配置里全部为 true、0 个 false，因为「关」不是另一个模型，而是缺一个
边界条件。现在判据是**逐标量**的：流向的定向开口 z 面 + 该标量在此面是
zeroGradient。本文件因此不再有 ON/OFF 对拍腿——OFF 那条腿测的就是缺陷本身。

三条腿的分工（不要合并）：
  * ``test_rebuild_writes_q4_from_the_face_state`` —— 修复本体：出口列 q4 槽 =
    r·w4·φ_face·(平衡因子)，含轴行/壁行。
  * ``test_uniform_field_is_a_fixed_point`` —— 物理判据：无流均匀场必须是
    不动点（静止 = 无通量），否则重建在面上注入或抹除标量。
  * ``test_driven_face_rebuilds_the_full_d2q5_equilibrium`` —— 驱动面上重建式与
    碰撞平衡态同式（4.5·u_z^2 - 1.5|u|^2 全保留），并自证本夹具的 u 大到足以
    分辨阶次（否则这条腿与一阶腿不可区分 = 没有牙）。这条腿只在**有流**夹具上
    成立：一阶展开在 u=0 时精确，静止腿看不见阶次之差。

判据教训（保留，别再犯）：旧的一阶 vs 二阶对拍第一版用「深处列中位数 减
出口列中位数」，读出一阶 57.7 K / 二阶 182.9 K，即「二阶更差」——那是判据自身
的错：把汇修掉之后参考列自己也变热了，跨列差于是把「全场都更接近初值」读成
「梯度更大」。锚在已知初值上的两把尺子（环加权库存、出口列偏离 T_init）才没有
这个歧义。**「相对某个会动的邻居的偏差」不能用来判一个会同时改变邻居的修复。**
"""
import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

_NR, _NZ = 12, 30
_T_INIT = 500.0
_STEPS = 200


def _build(zmin_flow=BC_FLOW.wall, u_in: float = 0.0):
    """空管 + 无化学 + 无辐射 + 无流动 + TF 全 zeroGradient；z-max = outlet_pressure。
    Trange=[0,1000] 让归一化 φ 与 K 1:1000 线性对应。

    `u_in` > 0 turns the z-min wall into a driven face and stamps that axial
    velocity: the face closure's order only shows up at first order in u_z, so a
    leg that wants to see the 4.5*u_z^2 - 1.5|u|^2 terms must drive a flow.
    """
    ti.init(arch=ti.cpu, offline_cache=False)
    s = LBM2DAxialSolver(
        Lx=float(_NR - 1), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
        isThermal=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, zmin_flow, BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    s.set_fluid_Trange([0.0, 1000.0])
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
    s.set_fluid_thermal_diff(0.2)   # d_lu=0.2：窗口内 ⇒ 子步 m=1
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_initial_temperature(_T_INIT)
    if u_in:
        # LU as declared (this fixture is dx = dt = 1, so u_lu == u_si).
        s.bc_v[2] = [0.0, float(u_in), 0.0]
    s.init_simulation()
    return s


def _bare_phi_K(s, col: int):
    """第 col 列的裸恢复宏观（K）：phi = Σ_q g_q / r。

    `_face_raw_temperature_K` 是它在出口列的特例——两者共用这一个定义，因为
    「重建是否成立」的判据一旦由两把尺子分别读数，就会各自漂移（A38 同族）。
    """
    phi = np.array([
        sum(float(s.TF_g_comp[q][i, col]) for q in range(5)) / float(s.r_field[i])
        for i in range(_NR)
    ])
    return s.TF_v_ref + s.TF_v_scale * phi


def _face_raw_temperature_K(s):
    """出口列的裸恢复宏观 φ = Σ_q g_q / r（绕开 apply_scalar_BC 的 zeroGradient
    宏观镜像——镜像把 TF_S[face] 写成内邻值，冷汇在 TF_S 上看不见）。"""
    return _bare_phi_K(s, _NZ - 1)


def _step(s, n):
    for _ in range(n):
        s.step()


def test_rebuild_writes_q4_from_the_face_state():
    """出口列 q4 槽 = r·w4·φ_face·(平衡因子)，全部行（含轴/壁）。"""
    s = _build()
    _step(s, 50)
    w4 = 1.0 / 6.0
    worst = 0.0
    for i in range(_NR):
        r = float(s.r_field[i])
        phi = float(s.TF_S[i, _NZ - 1])
        uz = float(s.v_raw[i, _NZ - 1][1])
        want = r * w4 * phi * (1.0 - 3.0 * uz + 4.5 * uz * uz - 1.5 * uz * uz)
        got = float(s.TF_g_comp[4][i, _NZ - 1])
        worst = max(worst, abs(got - want) / max(abs(want), 1e-30))
        assert got > 0.0, f"i={i}: q4 = {got} 仍为零（透明闭合未触达该行）"
    assert worst < 1e-5, f"q4 重建公式失配：最坏相对差 {worst:.2e}"


def test_uniform_field_is_a_fixed_point():
    """无流均匀场必须是精确不动点：静止 = 无通量。

    这条腿是「闭合存在」的可证伪判据——如果重建在面上多写或少写一点，出口列
    的裸恢复宏观会立刻偏离初值（整列重播种时代实测偏 ~1/6 当量）。
    """
    s = _build()
    _step(s, _STEPS)
    drift = float(np.abs(_face_raw_temperature_K(s) - _T_INIT).max())
    assert drift < 0.1, f"均匀场不是不动点：出口列 max|ΔT| = {drift:.4f} K"


def _build_species():
    """物种夹具：isChemical、单输运物种 A 均匀 1.0、无流、z-max=outlet_pressure、
    物种四面 zeroGradient（dx=dt=1，rho≈1 ⇒ 质量分数与绝对浓度同值）。"""
    ti.init(arch=ti.cpu, offline_cache=False)
    s = LBM2DAxialSolver(
        Lx=float(_NR - 1), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
        isChemical=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 0
    s.set_viscosity(0.02)
    s.set_specie("A", False, 100.0)
    s.set_specie_diff("A", 0.02)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.init_specie("A", 1.0)
    s.init_simulation()
    return s


def _species_inventory(s):
    k = s._nonfix_sp_idx[[i for i, sp in enumerate(s.species_objs)
                          if not sp.FIX and sp.name == "A"][0]]
    return sum(float(s.sp_g_comp[k][q].to_numpy().sum()) for q in range(5))


def test_species_uniform_rest_face_is_fixed_point():
    """物种侧同一条判据：无流均匀场的静止面必须无通量。"""
    s = _build_species()
    i0 = _species_inventory(s)
    for _ in range(_STEPS):
        s.step()
    frac = _species_inventory(s) / i0
    assert abs(frac - 1.0) < 0.01, f"物种静止面仍非无通量：I/I0 = {frac:.4f}"


def test_species_q4_rebuild_formula():
    """物种·公式：出口列 q4 = r·w4·sp_S·(平衡因子)，全部行。"""
    s = _build_species()
    for _ in range(50):
        s.step()
    k = s._nonfix_sp_idx[[i for i, sp in enumerate(s.species_objs)
                          if not sp.FIX and sp.name == "A"][0]]
    w4 = 1.0 / 6.0
    worst = 0.0
    for i in range(_NR):
        r = float(s.r_field[i])
        phi = float(s.sp_S[k][i, _NZ - 1])
        uz = float(s.v_raw[i, _NZ - 1][1])
        want = r * w4 * phi * (1.0 - 3.0 * uz + 4.5 * uz * uz - 1.5 * uz * uz)
        got = float(s.sp_g_comp[k][4][i, _NZ - 1])
        worst = max(worst, abs(got - want) / max(abs(want), 1e-30))
        assert got > 0.0, f"i={i}: 物种 q4 = {got} 仍为零"
    assert worst < 1e-5, f"物种 q4 重建公式失配：最坏相对差 {worst:.2e}"


def _q4_formulas(s):
    """(second-order target, first-order target, value written) over all rows."""
    w4 = 1.0 / 6.0
    out = []
    for i in range(_NR):
        r = float(s.r_field[i])
        phi = float(s.TF_S[i, _NZ - 1])
        u = s.v_raw[i, _NZ - 1]
        ur, uz = float(u[0]), float(u[1])
        want2 = r * w4 * phi * (1.0 - 3.0 * uz + 4.5 * uz * uz
                                - 1.5 * (ur * ur + uz * uz))
        want1 = r * w4 * phi * (1.0 - 3.0 * uz)
        got = float(s.TF_g_comp[4][i, _NZ - 1])
        out.append((want2, want1, got))
    return out


def test_driven_face_rebuilds_the_full_d2q5_equilibrium():
    """驱动出口面上 q4 = r*w4*phi*(1 - 3u_z + 4.5u_z^2 - 1.5|u|^2)。

    与 `_collision.py` 的 bgk_collide_D2Q5_axial 平衡态**同式**——这是本腿要的
    契约：边界重建与碰撞弛豫必须读同一份展开式，否则两者之差就是一个每步留在面上的
    标量源（它不在面通量 phi*u_z 的声明里，边界既不收也不付 => 虚假通量）。
    第二项断言（`worst_gap`）是活性自检：本夹具的 u 必须大到让两条式子可分辨，
    否则这条腿对「有没有二阶项」完全瞎。
    """
    s = _build(zmin_flow=BC_FLOW.inlet, u_in=0.2)
    _step(s, 50)
    assert np.all(np.isfinite(s.TF_S.to_numpy())), "驱动夹具 50 步内已 NaN"
    worst = 0.0
    worst_gap = 0.0
    for want2, want1, got in _q4_formulas(s):
        worst = max(worst, abs(got - want2) / max(abs(want2), 1e-30))
        # 两式的差 = 一阶截断会丢掉的那一项；它必须在本夹具上可见。
        worst_gap = max(worst_gap, abs(want2 - want1) / max(abs(want2), 1e-30))
    assert worst < 1e-5, f"二阶 q4 重建失配：最坏相对差 {worst:.2e}"
    assert worst_gap > 1e-3, (
        f"二阶与一阶在本夹具上不可分辨（最大相对差 {worst_gap:.2e}）："
        "面速度太小，这条腿什么都没测")
