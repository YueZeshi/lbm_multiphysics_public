"""ax `fixedValue` 面上的 TF 必须是**整列** Dirichlet —— 入口侧的那条腿在这里。

缺陷机理（qz350 A/B 实测，devlog e-46/e-50）：折入之前，`sync_scalar_g_at_boundary`
的判据是「全局开关 AND 流场面是定向开口」，而 `BC_FLOW.inlet` 就在 `_Z_FACE_DIRECTED`
里。于是 **fixedValue 入口也被当成透明面**、只重建「域外到达的那一个」种群，剩下的
4 个槽保留着从 j=1 送回来的热分布 —— 入口面名义上钉在 300 K，实际每步往域内注入
约 4/5 当量的热平衡态。读数：qz350 上 `j=0` 列 S 逐位相同，`j=1` 面温差 81.6 K
（近壁角 481→400 K），50 mm 内衰到 0.68 K。

为什么不是「另一个模型」：Dirichlet 面的定义就是**整个分布**等于处方值的平衡态。
只写一个槽得到的是「值钉住了、通量没钉住」的半边界 —— 守恒账在面上是错的，而
宏观场（S）看起来完全正常，所以有限性测试和 S 的读数都拦不住。

本模块的判据是面列的**库存恒等式**：

    Σ_q H_q(i, j_face) = r_i · φ_face          （Σ_q w_q = 1，与 u 无关）

透明闭合写的是 ``r·w_miss·φ·invar``，其余 4 槽来自流送 —— 除非分布恰好是平衡态，
否则这个和不等于 `r·φ`。所以它既钉「整列重播种」，又能证明「只补一个槽」是错的。
"""
import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

# 两个 BC 类型是 ti.static 分派 ⇒ 两次内核编译，单跑 ~90 s。与同族的
# `test_ax_tf_outlet_q4_closure.py`（156 s）一起放慢道。
pytestmark = pytest.mark.slow

_NR, _NZ = 10, 12
_T_INIT = 800.0
_T_INLET = 300.0
_U_IN = 0.01
_STEPS = 60


def _duct(phi_inlet: float = _T_INLET, fixed_inlet: bool = True):
    """净管：入口 z-min 是固定值面（默认），壁面绝热 ⇒ 唯一的驱动是入口水库。

    绝热壁是刻意的：壁面若也是 fixedValue，就无法区分「壁在加热」和「入口在注入」。
    """
    ti.init(arch=ti.cpu, offline_cache=False)
    s = LBM2DAxialSolver(
        Lx=float(_NR - 1), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
        isThermal=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    s.set_fluid_Trange([0.0, 1000.0])
    s.set_solid_Trange([0.0, 1000.0])
    s.set_TF_BC(0, BC.zeroGradient)
    s.set_TF_BC(1, BC.zeroGradient)          # 绝热壁：不参与驱动
    s.set_TF_BC(2, BC.fixedValue if fixed_inlet else BC.zeroGradient)
    s.set_TF_BC(3, BC.zeroGradient)
    s.set_TF_BC_value(2, phi_inlet)
    s.set_fluid_thermal_diff(0.2)
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_initial_temperature(_T_INIT)
    s.bc_v[2] = [0.0, _U_IN, 0.0]
    s.init_simulation()
    return s


def _column_inventory(s, j: int) -> np.ndarray:
    """第 j 列各行的 Σ_q H_q / r（裸恢复宏观 φ，绕开 TF_S 的镜像）。"""
    return np.array([
        sum(float(s.TF_g_comp[q][i, j]) for q in range(5)) / float(s.r_field[i])
        for i in range(_NR)
    ])


def test_inlet_column_is_the_full_d2q5_equilibrium_at_the_prescribed_value():
    """入口列每一行都必须满足 Σ_q g_q = r·φ_in（整列，不是一个槽）。

    同一次运行里再读数「它有没有真的喂进去」：绝热壁 + 均匀初值 800 K 的净管里，
    唯一能降温的来源就是入口水库，所以 j=1 被拉低是这条边界条件在起作用的证据
    （反向腿见 `test_a_zero_gradient_inlet_is_not_a_reservoir`）。
    """
    s = _duct()
    for _ in range(_STEPS):
        s.step()
    phi_in = float(s.bc_TF_val[2])
    got = _column_inventory(s, 0)
    worst = float(np.max(np.abs(got - phi_in) / np.maximum(phi_in, 1e-30)))
    assert worst < 1e-6, (
        f"入口列不是整列 Dirichlet：max|Σg/r − φ_in| / φ_in = {worst:.2e}。"
        f" 典型成因是只重建了「域外到达的那一个」种群，其余槽保留流送来的历史"
        f"（qz350 实测该缺陷在 j=1 造成 81.6 K 的近壁面温差）。"
        f" 逐行读数 {np.round(got / phi_in, 4)}（应为 1.0000）"
    )
    phi1 = _column_inventory(s, 1)
    T1 = float(s.TF_v_ref + s.TF_v_scale * phi1[1:].mean())  # 跳过轴行
    assert T1 < 0.9 * _T_INIT, (
        f"入口水库没有喂入：j=1 平均 T = {T1:.1f} K，初值 {_T_INIT:.0f} K"
        f"（= 入口列的通量没有跟上处方值，正是缺陷形态）"
    )


def test_a_zero_gradient_inlet_is_not_a_reservoir():
    """对照：同一夹具把入口改成 zeroGradient ⇒ 域内不该被拉凉。

    这条腿保证上一条测的是**边界类型**，不是「任何入口都会凉」（比如数值扩散）。
    """
    s = _duct(fixed_inlet=False)
    for _ in range(_STEPS):
        s.step()
    phi1 = _column_inventory(s, 1)
    T1 = float(s.TF_v_ref + s.TF_v_scale * phi1[1:].mean())
    assert T1 > 0.95 * _T_INIT, (
        f"zeroGradient 入口成了水库：j=1 平均 T = {T1:.1f} K（初值 {_T_INIT:.0f} K）"
    )
