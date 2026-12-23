"""ax 标量场（TF / TS / 物种）在 fixedValue 壁面处的离散极大值原理（回归夹具，
#15 + #17 / 台账 A1，已修复）。

机理（ §25.7.2(2f)/(2g)、
§25.7.6、§25.7.7、§25.7.8）：`scalarStreamMode: 20` 的逐面 F_des 记账按「格 i 记面 (i−1, i)」
分工，而修复前 `_flow.py` 让 fixedValue 壁格（i = nr−1）**跳过**记账——注释的理由是
「壁每步被重播，所以不必记」，那一句只处理了壁格自身的场，没处理**邻居从壁格收下的布**：
面 (nr−2, nr−1) 从此只走裸 pure-shift。壁格的布每步被
`sync_scalar_g_at_boundary` → `_reseed_scalar_face`（`_flow.py:3393-3414`）重播成
`g_q = r_{nr-1}·w_q·S_wall`，流进 nr−2 后被 nr−2 除以自己的 r 恢复
⇒ 归一化温度被放大 `r_{nr-1}/r_{nr-2}`（dx=1、nr=12 时 = 11.5/10.5 = 1.0952）。
`F_des` 里既有扩散项也有对流项（`u_face·r_face·φ_face`），所以裸 shift 同时
错算这两项——修 A1 时两项都要回到壁上。

本夹具刻意做成「空管 + 无化学 + 无辐射 + **无流动** + z 周期」，让壁面成为域内唯一的
热源、且其值就是域内上界 ⇒ 任何 `TF > T_wall` 都是求解器缺陷，与热化学无关。
（§25.7.6 曾疑「无流动复现不出来 ⇒ 过冲主要在对流携带」，那是 200 步没跑够；
§25.7.7 的 d_lu 扫描证明窗口内纯扩散就能违背，只是幅值 ∝ d_lu·t。）

对照腿的处置（scalarStreamMode 动物园删减 67883d6d 合并后适配）：mode 0 的
r-ratio 对照绿线随该语义一起删除（pure-shift + 逐链接记账成为唯一行为，mode 0 不再
可构造）；mode 16「轴线造能」特征线的对照腿同理失效（轴读出权威化 + 记账后该机制
已从代码移除）。四条测试的分工（不要合并成一条）：
  * `test_wall_face_booking_keeps_wall_value_as_bound` —— **A1 本身**：窗口内
    （d_lu=0.2 时子步 m=1，排除超窗增长模）以壁值为上界。修复前实测 +50 K 越界。
  * `test_profile_monotone_toward_wall_no_axis_artifact` —— 特征线：唯一行为的剖面
    必须单调贴向壁、内部峰值钉在**壁邻行**（i=nr−2）。轴线造能（已移除机制）若
    回归，峰值会移位到轴行——本测试报警，防止 A1 被洗成「未知来源」。
  * `test_ts_wall_face_booking_keeps_wall_value_as_bound` —— TS 的同构腿（#17）：
    同一机理、同一判据；TS 的边界重播取**盖章后的 TS_S** ⇒ 真 Dirichlet 水库，
    修复前越界 +67.21 K（比 TF 更大，因为固相 d_lu 同量级而无对流稀释）。
    机理在**本夹具的构造**里才成立：壁行 solid>0 ⇒ TS 真的跨面 (nr−2, nr−1) 输运。
    生产侧（`thin_layer_tube_ax*` + `compare_ax_pyrolysis`，10 个配置）虽然都写了
    `right: thermalSolid: fixedValue 873`，但**被盖章的壁行 i=nr−1 是 solid=0 的气格**
    （管壁环带止于 r=14/17 mm，域外沿行心 = 14.125/17.125 mm 已越出环带），而 TS 在
    solid<=0 的源格上**根本不做流送**（`_flow.py:2141-2149` 的 else 分支只原地保库存）
    ⇒ 该 A1 分支在这些配置里是 no-op（pre/post 双树 2000 步 TS 场逐位相同）。
    「键写了、873 K 却进不了固相输运」本身另属台账 A9（静默降级口），不是本夹具的缺陷。
  * `test_species_wall_reservoir_drives_interior_monotone` —— 物种的同构腿。契约随
    A8 修复（`dbf72774`，）从旧的「均匀内部场不动点 = 零穿透」升级为
    「壁 = 真 Dirichlet 水库」：壁值 2× 内部 ⇒ 内部单调升向壁值、以壁值为上界、
    峰值钉在壁邻行 nr−2。穿透方向的正向契约另由
    `test_ax_species_fixedvalue_reservoir.py` 承担，本腿只管极大值原理那半边。
    （物种重播取 `phi_own = Σg/r` 自带库存 ⇒ 「越界」判据本来看不到东西，
    能看到的仍是 A1 的本征特征 = 修复前均匀场 +1.6 % 漂移。）
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

# Trange=[0,1000] 让归一化值与「度」1:1000 线性对应，便于把 φ 的越界折成 K 报出来。
T_REF, T_MAX = 0.0, 1000.0
T_INIT = 200.0     # 冷启动
T_WALL = 800.0     # 唯一的 Dirichlet 热源，且是域内应有上界
NR = 12
NZ = 4
STEPS = 250
# 生产族落在 d_lu=0.4（DX=5e-4 / DT=1e-3 / D=1e-4 ⇒ 子循环 m=2 武装）。
# 0.2 是「窗口内 + 幅值够读」的取证点（m=1，越界 ≈ +50 K@250 步）。
D_LU_IN_WINDOW = 0.2


def _run(d_lu: float, steps: int = STEPS):
    """纯径向导热到 Dirichlet 壁；返回壁法向剖面（未换算的物理温度）。"""
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_fluid_Trange([T_REF, T_MAX])
    s.set_solid_Trange([T_REF, T_MAX])
    s.set_TF_BC(0, BC.zeroGradient)      # 轴
    s.set_TF_BC(1, BC.fixedValue)        # 壁 —— 被测的那一面
    s.set_TF_BC(2, BC.periodic)
    s.set_TF_BC(3, BC.periodic)
    s.set_fluid_thermal_diff(d_lu)       # dx=dt=1 ⇒ D_lu = d_lu，τ = 3·d_lu + 0.5
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_initial_temperature(T_INIT)    # 全域冷：壁是唯一热源
    s.set_TF_BC_value(1, T_WALL)
    s.init_simulation()
    for _ in range(steps):
        s.step()

    # TF_v_ref / TF_v_scale 是 Python 标量（_io.py:1240），S 存的是归一化值。
    return s.TF_v_ref + s.TF_v_scale * s.TF_S.to_numpy()


def _wall_excess(T: np.ndarray) -> tuple[float, int]:
    """壁邻侧越界量 [K] 与所在行 i。

    轴行 i≤1 被排除：那里的越界属 mode-16/19/21 的轴线造能（另一条已记录机制，
    见 `test_axis_pump_...`），把它算进 A1 会把两条机制混成一条。
    壁列 i=nr−1 自己每步被盖章，恒等于 T_WALL，也不算越界。
    """
    band = T[2: NR - 1]
    i_row = int(np.argmax(band)) // band.shape[1] + 2
    return float(band.max() - T_WALL), i_row


def test_wall_face_booking_keeps_wall_value_as_bound() -> None:
    """A1 本身：修复后 mode 20 在窗口内（d_lu=0.2 ⇒ 子步 m=1，排除超窗增长模）
    不再越过 Dirichlet 壁值。修复前实测 +50 K 量级 @ 250 步。"""
    T = _run(d_lu=D_LU_IN_WINDOW)
    over, i_row = _wall_excess(T)
    # 1e-9 K 的容差：fp32 下盖章值的往返误差远小于此（越界实测是几十 K 量级）。
    assert over <= 1e-9, (
        f"d_lu={D_LU_IN_WINDOW}: TF 越过 Dirichlet 壁值 {over:.4f} K，"
        f"argmax 在 i={i_row}（壁列 = {NR - 1}，未记账面的裸 shift 预测贴在 i={NR - 2}）"
    )


def test_profile_monotone_toward_wall_no_axis_artifact() -> None:
    """特征线：唯一行为下剖面径向单调贴向壁、内部峰值钉在壁邻行 nr−2。
    轴线造能（已移除的 mode-16 机制）若回归，峰值会移位到轴行——本测试报警。"""
    T = _run(d_lu=D_LU_IN_WINDOW)
    prof = T.mean(axis=1)
    over, i_row = _wall_excess(T)
    assert i_row == NR - 2, (
        f"内部峰值应在壁邻行 nr−2={NR - 2}，实测 i={i_row}：疑似轴线/内部造能回归"
    )
    assert over <= 1e-9, f"峰值行温度 {over:.4f} K 超壁值：极大值原理破坏"
    # 壁邻行以内的剖面应单调递增贴向壁（排除轴格 r_0=dx/2 的读出格点）。
    diffs = np.diff(prof[1: NR - 1])
    assert (diffs > 0).all(), f"剖面应单调贴向壁，实测 {diffs}"


# ── TS / 物种的同构腿（#17）─────────────────────────────────────────────────
# 同一条记账分工（「格 i 记面 (i−1,i)」）在 TS 与物种上各有一份同构跳过，机理
# 与 TF 完全相同：跳过壁格自己的面 ⇒ 面 (nr−2, nr−1) 走裸 pure-shift ⇒ 壁出向
# 携带按 r_wall/r_nb 超权重搬进邻居。
#
# 两腿的差别在**边界重播用的是谁的量**（`sync_scalar_g_at_boundary`）：
#   * TS 用**盖章后的 TS_S**（= Dirichlet 值）⇒ 真水库 ⇒ 与 TF 一样的越界签名。
#     修复前实测 +67.21 K @ 250 步（d_lu=0.2、nr=12），比 TF 的 +50 K 更大。
#     ⇒ 这条**在生产里活着**：`configs/thin_layer_tube_ax*.yaml` 与
#        `compare_ax_pyrolysis.yaml` 的径向壁面就是 `thermalSolid: fixedValue`。
#   * 物种用 `phi_own = Σg_comp/r`（本格自带库存，质量守恒的 #化学量纲审计修法）
#     ⇒ 壁的 Dirichlet 值**不入库**（本夹具实测：内部 0 在 250 步内保持精确 0）。
#     所以物种腿看不到「越界」，能看到的仍是 A1 的本征特征：**均匀内部场必须是
#     不动点**。修复前 0.5 → 0.5077（+1.6 %，壁列仍被 stamp 成 1.0）；修复后精确。
#     注：物种 fixedValue 面「不入料」本身是另一条台账项（A8，静默降级口），
#     不在本文件的契约范围内——若将来把它改成真 Dirichlet 注入，本测试第二条
#     断言（不动点）会因物理改变而需重写，越界断言仍成立。
PHI_INIT = 0.5      # 物种腿的内部均匀值


def _run_ts(steps: int = STEPS) -> np.ndarray:
    """整域多孔 + TS 从 fixedValue 壁径向导热；返回固体温度的物理值场。"""
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, isPoro=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_fluid_Trange([T_REF, T_MAX])
    s.set_solid_Trange([T_REF, T_MAX])
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
    # TS 只在 solid>0 的格上输运：全域多孔才能让壁成为域内唯一热源。
    s.solid.fill(0.5)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_solid_thermal_diff(D_LU_IN_WINDOW)   # dx=dt=1 ⇒ d_lu = D
    s.set_solid_capacity(1500.0)
    s.set_solid_conductivity(0.2)
    s.TS_S.fill(T_INIT / T_MAX)
    s.TF_S.fill(T_INIT / T_MAX)
    s.set_TS_BC(1, BC.fixedValue)              # 壁 —— 被测的那一面
    s.set_TS_BC_value(1, T_WALL)
    s.init_simulation()
    for _ in range(steps):
        s.step()
    return s.TS_v_ref + s.TS_v_scale * s.TS_S.to_numpy()


def _run_sp(steps: int = STEPS) -> np.ndarray:
    """净管 + 单一惰性物种，壁面 fixedValue；返回该物种的浓度场。"""
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_fluid_Trange([T_REF, T_MAX])
    s.set_solid_Trange([T_REF, T_MAX])
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
        s.set_species_BC(face, BC.zeroGradient)
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_fluid_thermal_diff(D_LU_IN_WINDOW)
    s.set_specie("N2", False, 28.0)
    s.set_specie_diff("N2", D_LU_IN_WINDOW)
    s.set_inert_specie("N2")
    s.TF_S.fill(T_INIT / T_MAX)
    s.TS_S.fill(T_INIT / T_MAX)
    s.sp_S[0].fill(PHI_INIT)
    s.set_species_BC(1, BC.fixedValue)          # 壁 —— 被测的那一面
    s.set_specie_BC_value("N2", 1, 2 * PHI_INIT)   # 壁值 = 2× 内部（上界）
    s.init_simulation()
    for _ in range(steps):
        s.step()
    return s.sp_S[0].to_numpy()


def test_ts_wall_face_booking_keeps_wall_value_as_bound() -> None:
    """TS 的 A1 同构腿：修复后壁值为域内上界、内部峰值贴在壁邻行。
    修复前实测 +67.21 K @ 250 步（argmax i=nr−2）。"""
    TS = _run_ts()
    over, i_row = _wall_excess(TS)
    assert over <= 1e-9, (
        f"TS 越过 Dirichlet 壁值 {over:.4f} K，argmax 在 i={i_row}"
        f"（未记账壁面的裸 shift 预测贴在 i={NR - 2}）"
    )
    assert i_row == NR - 2, f"内部峰值应在壁邻行 nr−2，实测 i={i_row}"
    diffs = np.diff(TS.mean(axis=1)[1: NR - 1])
    assert (diffs > 0).all(), f"TS 剖面应单调贴向壁，实测 {diffs}"


def test_species_wall_reservoir_drives_interior_monotone() -> None:
    """物种壁面 = 真 Dirichlet 水库（A8 修复，）：壁值 2× 内部时，
    内部单调升向壁值、不越界（极大值原理保留）、剖面峰值钉在壁邻行。
    旧契约「均匀场不动点（零穿透）」随 A8 语义修复退役——同日
    test_ax_species_fixedvalue_reservoir.py 接管穿透方向的正向契约。"""
    phi_60 = _run_sp(steps=60)
    phi_250 = _run_sp(steps=STEPS)
    band_60 = phi_60[1: NR - 1]
    band_250 = phi_250[1: NR - 1]
    wall_val = 2 * PHI_INIT
    # 单调升向壁值：60 步已在途中、250 步更近，且永不越过壁值。
    assert band_60.mean() > PHI_INIT, band_60.mean()
    assert band_250.mean() > band_60.mean(), (band_60.mean(), band_250.mean())
    assert band_250.max() <= wall_val + 1e-5, band_250.max()
    # 剖面峰值钉在壁邻行（A1 的极大值原理半边保留）。
    # band 是 (i, j) 二维片 ⇒ argmax 给扁平下标，必须先除回 nz 才是行号
    # （与本文件 _wall_excess 同一口径；漏掉会把「行 9 / 列 0」读成「行 36」）。
    # 这条腿自 e6584f39 加入起从未绿过（pristine HEAD 上复现同一读数 0.9118908/36）——
    # 是测试自身的手误，不是求解器缺陷；前三条判据一直在有效执行。
    # （独立发现登记：solver-format-unification 线同期以另一口径修的同一处手误；
    #  本版取更强的判据 —— 单个最热格必须在壁邻行。）
    i_peak = int(np.argmax(band_250)) // band_250.shape[1]
    assert i_peak == len(band_250) - 1, (
        f"峰值行 {i_peak} ≠ 壁邻行 {len(band_250)-1}"
    )

