"""ax IBM 合力重构（环体积加权）的代数门 —— feat/ibm-3d-ax 收口。

``f_ibm`` 是**体积力密度**：ax 的子午格 (i,j) 代表环体积 ``2π r_i,lu dx²``，
而流碰撞注入点是 ``a += f_ibm/ρ``（3D 体积力口径），所以物理力只能是

    F = 2π Σ_ij r_i,lu f_ibm[i,j,·]

**面的（线积分）和不是力**——实测未加权和只到环加权的 0.011…0.027 倍。
四条门各自钉住这条重构的一半，且全部与流动无关（一步即判）：

1. 交付精确性（Σ_cells f_ibm == Σ_m F_m），支持域被轴/壁裁切时仍成立
   ⇒ 决定了 ``hydro_force()`` 读**场**求和而不是标记求和；
2. 环加权质心一致性（单标记：场环加权 == 2π r_m F_m）；
3. 活性自检（纯 Python，零 JIT）：门限 1e-5 的**齿**来自「核的格架位置」与
   「环权重读的 r_field」口径一致，而不是标记落点——φ4 的径向一阶矩在
   p=i+0.5 与 p=i 两处同为机器 0，只有两者之间露出核离散误差；
4. 反例门：不加权和必须与环加权差出量级。

门限出处 = ``scripts/experiments/ax_ibm_ring_weight_calibration.py``
（``predict`` = 第 3 条的解析预测，``jit`` = 第 1/2/4 条的实测读数）。

**为什么独立成模块**：本文件的腿各建一个 Taichi 求解器，而本机（Windows
原生 + Taichi 1.7.4）在同进程累积 ~9 个求解器/JIT 变体后会在 kernel launch
上 access violation（与 AGENTS 记载的「同进程装 N 个求解器 = 环境级编译错」
同族）。串行 runner 每模块一个子进程 ⇒ 拆开即稳。
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, IBM_MODEL, STREAMING_MODEL

_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    """按文件路径加载 scripts/ 下的判决台（``scripts`` 不是包）。"""
    path = _ROOT / "scripts" / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_ax(nr: int = 24, nz: int = 80, nu: float = 0.02, drive: float = 2e-5):
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    # ax ext_f 布局 = [径向, 轴向, 未使用]（_ext_acc 硬编码第三分量为 0）
    s.ext_f[None] = ti.Vector([0.0, drive, 0.0])
    s.flow.init_flow_strict()
    return s


def _meridian_circle(a: float, z_c: float, spacing: float = 1.0) -> np.ndarray:
    """子午线圆周标记（绕轴旋转成球）；含 r=0 极点 ⇒ 支持域被轴裁切。"""
    n = max(8, int(round(2.0 * np.pi * a / spacing)))
    ph = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([a * np.sin(ph), z_c + a * np.cos(ph)]).astype(np.float32)


def _ring_and_totals(s):
    """场环加权 / 场面和 / 标记力 三个读数（f64 求和，避开 f32 累加地板）。"""
    f_ibm = s.ibm.f_ibm.to_numpy().astype(np.float64)
    r_lu = s.ibm.ring_volume_weight_lu().astype(np.float64)
    return (2.0 * np.pi * np.einsum("i,ijk->k", r_lu, f_ibm),
            f_ibm.sum(axis=(0, 1)),
            s.ibm.marker_force.to_numpy().astype(np.float64))


@pytest.fixture(scope="module")
def solver():
    """单求解器跨腿复用：``_ibm_clear_f`` 每步清零 f_ibm，标记由
    ``set_markers`` 整体替换（铺撒/插值核一律按 ``n_markers`` 门控，
    历史行不会被读）⇒ 恒等式与历史步数无关；而本进程内多建求解器会触发
    环境级 access violation（见模块 docstring）。"""
    s = _make_ax()
    s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    s.ibm.update_guo_factor()
    return s


class TestAxIbmRingWeighting:
    """ax 合力重构的四条代数门（与流动无关，一步即判）。"""

    def _spread(self, solver, pos: np.ndarray, u_axial: float = 1e-3):
        vel = np.zeros_like(pos)
        vel[:, 1] = u_axial
        solver.ibm.set_markers(pos, vel.astype(np.float32))
        solver.step()
        return solver

    def test_delivery_is_exact_even_when_axis_clips_the_support(self, solver):
        """Σ_cells f_ibm == Σ_m F_m —— 支持域被轴/壁裁切也不丢力。

        这条决定了 ``hydro_force()`` 必须读**场**求和而不是标记求和：
        极点标记（r=0）的 4×4 支撑有半壁落在 i<0，归一化按本格 Σw 做，
        交付仍精确。
        """
        pos = _meridian_circle(5.0, 40.0)
        self._spread(solver, pos)
        _, field_total, mk = _ring_and_totals(solver)
        marker_total = mk[: len(pos)].sum(axis=0)
        assert abs(marker_total[1]) > 0.0, "标记力恒零 = 通道死，恒等式空转"
        rel = abs(field_total[1] - marker_total[1]) / abs(marker_total[1])
        assert rel < 1e-4, f"f_ibm 交付不精确：场和 {field_total[1]:.6e} vs 标记和 {marker_total[1]:.6e}"

    def test_ring_weighted_field_force_equals_marker_ring_force(self, solver):
        """环加权质心一致性：单标记时 场环加权 == 标记环加权 2π r_m F_m。

        这条**不**依赖标记落在哪个半径上：现行格架（支撑原点
        ``i0 = floor(p−0.5)``、节点位 ``i+0.5``、环权重 ``r_field=(i+0.5)dx``）
        让 4 点 φ4 的径向一阶矩在 p=i+0.5 与 p=i 两处都精确为 0（标定实测
        同为 1e-8 量级），只在两者之间露出 ~2e-2 lu 的核离散误差。因此判据
        选格中心只是「无核误差」的干净读数点，而不是判别来源；判别来源是
        口径一致性，由 ``test_node_frame_regression_has_teeth`` 给出。
        """
        i, j = 6, 40
        pos = np.array([[i + 0.5, float(j)]], dtype=np.float32)
        self._spread(solver, pos)
        field_ring, _, mk = _ring_and_totals(solver)
        marker_ring = 2.0 * np.pi * pos[0, 0] * mk[0]
        assert abs(marker_ring[1]) > 0.0, "标记力恒零 = 通道死"
        rel = abs(field_ring[1] - marker_ring[1]) / abs(marker_ring[1])
        assert rel < 1e-5, (
            f"环加权质心偏差 {rel:.3e}（同口径应为≈0）——核位置与 r_field "
            "口径分家时该量为 3.4e-2…8.3e-2")

    def test_node_frame_regression_has_teeth(self):
        """活性自检（纯 Python，零 JIT）：1e-5 门既有裕度又有齿。

        把「核把格点 i 当成位于 ``i``，而环权重仍读 ``r_field=(i+0.5)dx``」
        这一回归形态（= 修掉的半格 bug）解析地算出来：在
        p=i+0.5 与 p=i 两处它给出**干净的 +0.5 lu 整架平移**（相对量
        3.4 % @ r=14.5 … 8.3 % @ r=6.0），而同口径在这两处的一阶矩
        **精确为 0** ⇒ 门限 1e-5 之上留着 3 个量级的齿。只有两点之间
        （p=i+0.8）同口径才露出 1e-3…1e-2 的核离散偏差（回归形态 = 0.5 +
        自身核误差）—— 这正是「判据位置不是判别来源、口径一致性才是」的
        证据，防止将来有人拿「把标记挪个位置」当门的齿。
        """
        cal = _load_script("ax_ibm_ring_weight_calibration")
        rels_cell, rels_node = [], []
        for i in (6, 10, 14):
            for p in (i + 0.5, float(i), i + 0.8):
                cc = cal.ring_centroid(p, True) - p
                nd = cal.ring_centroid(p, False) - p
                rels_node.append(abs(nd) / p)
                if p in (i + 0.5, float(i)):
                    assert abs(cc) < 1e-12, (
                        f"同口径一阶矩在 r_m={p} 不再精确（{cc:.3e}）")
                    assert nd == pytest.approx(0.5, abs=1e-12), (
                        f"口径回归失去 +0.5 lu 签名（r_m={p}）——判别量本身已变")
                else:
                    # 两点之间：同口径只剩核离散误差，回归 = 0.5 + 自身核误差
                    assert 1e-3 < abs(cc) / p < 1e-2, (
                        f"核离散地板读数 {abs(cc) / p:.3e} 离开 1e-3…1e-2 带")
                    assert 0.5 < nd < 0.56, f"node-frame 偏移 {nd:.4f} 出带"
                    rels_cell.append(abs(cc) / p)
        # 齿：最小口径回归签名（0.5/14.5 = 3.4 %）在 1e-5 门之上 3 个量级；
        # 且比同位置的核离散误差大 1 个量级以上 ⇒ 两者不会混同。
        assert min(rels_node) / 1e-5 > 1e3, (
            f"最小口径回归 {min(rels_node):.3e} 与 1e-5 门已同量级 ⇒ 门失去齿")
        assert min(rels_node) / max(rels_cell) > 3.0, (
            "口径回归与核离散误差已经同量级 ⇒ 判据无法区分两者")

    def test_unweighted_meridional_sum_is_not_a_force(self, solver):
        """反例门：面和（线积分）与环加权力必须差出量级，否则加权是装饰。"""
        pos = _meridian_circle(5.0, 40.0)
        self._spread(solver, pos)
        ring, unweighted, _ = _ring_and_totals(solver)
        assert abs(ring[1]) > 0.0
        ratio = abs(unweighted[1] / ring[1])
        assert abs(ratio - 1.0) > 0.5, (
            f"未加权和与环加权差 {ratio:.3f}×——加权门失去判别力")


def test_hs_analysis_windows_are_per_ruler():
    """HS 腿两把尺子的末段窗必须**各按各的长度**（零 JIT 纯代数门）。

    判据台把 `hydro_force`（每 ``sample`` 步）与 MEM 壁通量（每 ``probe_every``
    步）两条历史各自平均，但原实现只按 ``len(d_ibm)`` 算一枚窗就套给 ``d_mem``：
    默认 ``probe_every=200 < sample=1000`` ⇒ d_mem 长 5 倍，那枚切片落在 d_mem 的
    **前 3/4**（两把尺子被平均在不同时间段），而短腿给**空片** → NaN 一路打印。
    本门用「回归形态 = 复用 d_ibm 的起点」作齿，钉住「每把尺子自己的尾窗」。
    """
    hs = _load_script("ax_ibm_hs_drag")
    for n_ibm, n_mem in ((6, 50), (12, 100), (5, 25), (9, 9), (4, 40)):
        t_ibm, t_mem = hs.tail_slices(n_ibm, n_mem)
        s_ibm = t_ibm.start if t_ibm.start is not None else 0
        s_mem = t_mem.start if t_mem.start is not None else 0
        c_ibm, c_mem = n_ibm - s_ibm, n_mem - s_mem
        # 每把尺子：窗 = 自己长度的末 1/4，起点落在自身后半段
        assert s_ibm == int(np.floor(0.75 * n_ibm)) and s_mem == int(np.floor(0.75 * n_mem))
        assert s_ibm >= n_ibm // 2 and s_mem >= n_mem // 2
        assert c_ibm >= 1 and c_mem >= 1
        # 齿：回归形态（d_mem 复用 d_ibm 的起点）必须与正确窗**不同**
        regressed_start = n_ibm - (n_ibm - s_ibm)      # = s_ibm，套到 d_mem 上
        if n_mem != n_ibm:
            assert regressed_start < s_mem, (
                f"n_ibm={n_ibm} n_mem={n_mem}：复用窗与自身尾窗重合 ⇒ 门失去齿")
    # 短腿边界：末 1/4 少于 2 点时判据腿必须响亮报错（leg_sphere 里的 ValueError），
    # 而不是把 NaN 打进报表——这里钉「何时该报错」的判据本身。
    for n in (1, 2):
        t, _ = hs.tail_slices(n, n)
        assert n - (t.start or 0) < 2
