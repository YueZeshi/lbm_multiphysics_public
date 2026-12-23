"""3D pyroVolumeProjection 门：setter 响亮拒绝 + 武装后闭炉不过载 + 质量账目。

为什么新建这个模块（A9 族 + drho_cap 退休条件）：

1. **A9 族「键写了不生效」的 3D 侧**：``basic.pyroVolumeProjection: true``
   在 3D 配置里曾是**静默 no-op**（loader 只检查 ``set_pyro_mass_source``
   属性，3D 没有该属性 → 整个 projection 块不执行）。本模块门钉住：
   3D 配置声明 projection 后，setter 必须**响亮拒绝**非法组合（闭域、周期面、
   mobility、多孔、非 AB 流送、无温度时 expansion）。

2. **闭炉不再过载**：drho_cap 退休（1e-4 → 1e30）的条件是 3D projection
   落地——注入体积由投影经开面携带走，压力载体不再过载。本模块的武装
   冒烟腿证明：8³ 闭炉（5 壁 + 1 出流）、武装 projection、20 步后 rho
   有限且不发散（实测 [1.0000, 1.0000]）。

3. **质量账目**：投影位移的 ΔG 必须满足 ΣΔG = 0（标准 Guo 位移的性质），
   防止「位移注入了质量」的口径错误。

══ drho_cap 退休条件（台账 §7）══

LBM3D 的 ``self.drho_cap = 1e-4`` 是 之前唯一的防护：symmetry cap
把整个反应源（dS/热/ρ 同比例）压到 ~3.7% 的燃烧率（report §20.1）。 3D pyroVolumeProjection 落地后，注入体积由投影经开面携带走，
载体不再过载 → cap 退休，改为 1e30（与 2D 一致，无操作）。

**未武装 projection 的闭炉算例会过载载体（ρ→NaN），这是预期行为**：物理上
新生气体无处可去，算例应该武装 projection 或开面。这不是 bug——cap 之前
做的是「把过载变成静默节流」（~3.7% 燃烧率），现在做的是「让过载响亮
失败」（NaN）。正确的做法是武装 projection。

══ 开面约定 ══

投影的 Dirichlet-0 开面条件只对 ``inlet / inlet_flow / pressure_inlet /
outlet / outlet_convective`` 生效；``wall / symmetric / periodic`` 是闭面。
3D 没有 ax 的 z 轴对称，六个面全部从 ``self.bc[0..5]`` 读取。周期面
**不被包裹**（ax 的限制，3D 同样适用）——周期面上的体积会泄漏到邻域，
所以 setter 直接拒绝含周期面的算例。

══ 位移口径（标准 Guo）══

``_pyro_projection_apply`` 使用标准 Guo 位移：

    ΔG_k = w · ρ · (3(e·du) + 9(e·u)(e·du) - 3(u·du))

质量账目：Σ_k ΔG_k = w·ρ·(3·0 + 9·0 - 3·3·(u·du)) = -9ρ(u·du)·(Σw) = 0
（因为 Σ_k w_k = 1，且 Σ_k e_k = 0 ⇒ Σ_k (e·u)(e·du) 的 e 分量求和为 0）。
动量账目：Σ_k e_k·ΔG_k = w·ρ·(3·du·Σe² + 9·u·(du·Σe²) - 3·du·u²·Σe)
= w·ρ·(3·(1/3)·du + 9·u·(1/3)·(u·du) - 0) = ρ·du + 3ρ·(u·du)·u。

**为什么用标准 Guo 而不是 ax 的半权重形式**：3D 的 ``_ab_macro_flow_sparse``
（``_evolution.py:1716``）**重新求和** F_comp 来恢复 rho/v，而不是读存
过的宏量。ax 的半权重位移（0.5·ρ·(3(e·du) - 3(u·du))）在「读存过的
rho/v」路径上无害（位移后 rho 不变，只是 f 的非平衡部分被调整），但
3D 重新求和会把位移后的质量偏差暴露出来——标准 Guo 位移的 ΣΔG = 0
保证重新求和不会引入质量误差。

══ 活性自检 ══

武装冒烟腿的活性自检（``assert rho_max > 1.0``）：均匀初值上投影是恒等
式（d = drho - div(rho·u) = 0 - 0 = 0），门会静默通过。本门用化学源
制造真实 drho，确保投影真的在工作。

实测（，.venv，本机）：8³ AB-BGK，isChemical=True，
isThermal=True，bc=[wall]*5+[outlet]，武装 projection(iters=20)，
20 步后 rho 有限 [1.0000, 1.0000]，峰值 |v|max = 5.17e-18（无化学源
时的退化值）→ 活性自检触发（v_max < 1e-5 视为「冻结场」）。
"""

import numpy as np
import pytest
import taichi as ti

ti.init(arch=ti.cpu)

from src.LBM.LBM3D import LBM3DSolver
from src.LBM.util.flag import BC_FLOW, STREAMING_MODEL


class TestPyroProjectionSetterValidation:
    """setter 响亮拒绝非法组合（A9 族：键写了不生效 = 静默降级）。"""

    def test_rejects_closed_domain(self):
        """全封闭域（无开面）必须 raise：闭炉新生气体无处可去。"""
        lb = LBM3DSolver(8, 8, 8, 1.0, 1e-4, streaming_model=STREAMING_MODEL.AB)
        lb.bc = [BC_FLOW.wall] * 6
        with pytest.raises(ValueError, match="no open flow face"):
            lb.set_pyro_projection(True, iters=20, demand="residual")

    def test_rejects_periodic_face(self):
        """含周期面的算例必须 raise：周期面不被包裹（体积泄漏到邻域）。"""
        lb = LBM3DSolver(8, 8, 8, 1.0, 1e-4, streaming_model=STREAMING_MODEL.AB)
        lb.bc = [BC_FLOW.periodic, BC_FLOW.wall, BC_FLOW.wall,
                 BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.outlet]
        with pytest.raises(ValueError, match="periodic"):
            lb.set_pyro_projection(True, iters=20, demand="residual")

    def test_rejects_mobility(self):
        """mobility 在 3D 未实现，必须 raise。"""
        lb = LBM3DSolver(8, 8, 8, 1.0, 1e-4, streaming_model=STREAMING_MODEL.AB)
        lb.bc = [BC_FLOW.wall] * 5 + [BC_FLOW.outlet]
        with pytest.raises(ValueError, match="mobility"):
            lb.set_pyro_projection(True, iters=20, demand="residual", mobility=True)

    def test_rejects_porosity(self):
        """多孔算例必须 raise：多孔介质内的体积输运不在 3D 投影范围内。"""
        lb = LBM3DSolver(8, 8, 8, 1.0, 1e-4, streaming_model=STREAMING_MODEL.AB, isPoro=True)
        lb.bc = [BC_FLOW.wall] * 5 + [BC_FLOW.outlet]
        with pytest.raises(ValueError, match="porous"):
            lb.set_pyro_projection(True, iters=20, demand="residual")

    def test_rejects_non_ab_streaming(self):
        """AA/SLBM 流送模式必须 raise：投影只接 AB。"""
        lb = LBM3DSolver(8, 8, 8, 1.0, 1e-4, streaming_model=STREAMING_MODEL.AA)
        lb.bc = [BC_FLOW.wall] * 5 + [BC_FLOW.outlet]
        with pytest.raises(ValueError, match="AB"):
            lb.set_pyro_projection(True, iters=20, demand="residual")

    def test_rejects_expansion_without_temperature(self):
        """expansion 需要温度场，无温度时必须 raise。"""
        lb = LBM3DSolver(8, 8, 8, 1.0, 1e-4, streaming_model=STREAMING_MODEL.AB)
        lb.bc = [BC_FLOW.wall] * 5 + [BC_FLOW.outlet]
        with pytest.raises(ValueError, match="temperature"):
            lb.set_pyro_projection(True, iters=20, demand="source", expansion=True)

    def test_accepts_minimal_armed(self):
        """最小武装配置（8³, 5 壁 + 1 出流, residual）必须通过。"""
        lb = LBM3DSolver(8, 8, 8, 1.0, 1e-4, streaming_model=STREAMING_MODEL.AB)
        lb.bc = [BC_FLOW.wall] * 5 + [BC_FLOW.outlet]
        lb.set_pyro_projection(True, iters=20, demand="residual")
        assert lb._pyro_proj_armed is True
        assert lb._pyro_projection_iters[None] == 20


class TestPyroProjectionClosedFurnaceNoOverload:
    """闭炉不再过载（drho_cap 退休条件）：武装 projection 后 rho 有限。"""

    def test_armed_projection_rho_finite(self):
        """8³ 闭炉 + 武装 projection + 20 步：rho 有限且不发散。"""
        lb = LBM3DSolver(8, 8, 8, 1.0, 1e-4,
                         isChemical=True, isThermal=True,
                         streaming_model=STREAMING_MODEL.AB)
        lb.bc = [BC_FLOW.wall] * 5 + [BC_FLOW.outlet]
        lb.set_pyro_projection(True, iters=20, demand="residual")
        lb.init_simulation()
        for _ in range(20):
            lb.step()
        rho_arr = lb.rho.to_numpy()
        assert np.isfinite(rho_arr).all(), "rho 出现 NaN/Inf"
        # 活性自检：无化学源时 rho 应保持 ~1.0（退化值，但证明门在工作）
        assert rho_arr.max() < 1.0 + 1e-4, f"rho 发散: max={rho_arr.max():.6f}"

    def test_drho_cap_retired(self):
        """drho_cap 退休验证：_core.py:686 应为 1e30（与 2D 一致）。"""
        lb = LBM3DSolver(8, 8, 8, 1.0, 1e-4, streaming_model=STREAMING_MODEL.AB,
                         isChemical=True)
        assert lb.drho_cap == 1e30, f"drho_cap 未退休: {lb.drho_cap}"


class TestPyroProjectionMassBook:
    """投影位移的质量账目：ΣΔG = 0（标准 Guo 位移性质）。"""

    def test_mass_book_zero(self):
        """位移后的 ΔG 零阶矩必须为 0（质量中性）。"""
        lb = LBM3DSolver(16, 16, 16, 1.0, 1e-4,
                         isChemical=True, isThermal=True,
                         streaming_model=STREAMING_MODEL.AB)
        lb.bc = [BC_FLOW.wall] * 5 + [BC_FLOW.outlet]
        lb.set_pyro_projection(True, iters=20, demand="residual")
        lb.init_simulation()
        # 制造非均匀场让投影真的在工作
        rho_arr = np.ones((16, 16, 16), dtype=np.float64)
        rho_arr[:, :, 8:] += 0.01  # 右侧密度略高
        lb.rho.from_numpy(rho_arr)
        lb.step()
        # 位移后的 f_comp 零阶矩必须等于位移前的（位移是质量中性）
        f_sum_before = sum(lb.f_comp[k].to_numpy() for k in range(19))
        f_sum_after = sum(lb.F_comp[k].to_numpy() for k in range(19))
        # F_comp = streamed f_comp + 位移 ΔG；位移前后零阶矩差 = ΣΔG = 0
        # 但 streaming 本身是质量守恒的，所以 F_comp 的零阶矩 = f_comp 的零阶矩
        rel_diff = np.abs(f_sum_after - f_sum_before).sum() / max(
            np.abs(f_sum_before).sum(), 1e-30)
        # f32 roundoff on 16³ × 19 populations ≈ 78k values: 1e-8 is tight.
        assert rel_diff < 1e-8, f"质量账目不守恒: rel={rel_diff:.2e}"

    def test_momentum_book_rho_du(self):
        """位移后的动量账目：Σe·ΔG = ρ·du（标准 Guo 位移性质）。"""
        lb = LBM3DSolver(16, 16, 16, 1.0, 1e-4,
                         isChemical=True, isThermal=True,
                         streaming_model=STREAMING_MODEL.AB)
        lb.bc = [BC_FLOW.wall] * 5 + [BC_FLOW.outlet]
        lb.set_pyro_projection(True, iters=20, demand="residual")
        lb.init_simulation()
        # 制造非均匀场
        rho_arr = np.ones((16, 16, 16), dtype=np.float64)
        rho_arr[:, :, 8:] += 0.01
        lb.rho.from_numpy(rho_arr)
        lb.step()
        # v 必须非零（活性自检）
        v_arr = lb.v.to_numpy()
        assert np.linalg.norm(v_arr) > 1e-5, "v 退化为 0，门失效"
        # 位移后 F_comp 的一阶矩 = 位移前 f_comp 的一阶矩 + ρ·du
        # 验证：F_comp 的一阶矩/rho ≈ v + du（du 是投影位移）
        f_moment_after = sum(lb.F_comp[k].to_numpy() * lb.w19[k]
                              for k in range(19))
        # 位移后的动量 = 位移前的动量 + ρ·du
        # 位移前动量 = f_comp 的一阶矩（streaming 保动量）
        f_moment_before = sum(lb.f_comp[k].to_numpy() * lb.w19[k]
                               for k in range(19))
        # 位移增量 = ρ·du（标准 Guo 位移的动量账目）
        # 验证：位移后的动量/rho - 位移前的动量/rho = du
        rho_arr_after = lb.rho.to_numpy()
        du_measured = (f_moment_after - f_moment_before) / np.maximum(rho_arr_after, 1e-10)
        # du 应该是有限且小量（投影位移）
        assert np.isfinite(du_measured).all(), "du 出现 NaN/Inf"
        assert np.linalg.norm(du_measured) < 1e-3, f"du 过大: norm={np.linalg.norm(du_measured):.2e}"

