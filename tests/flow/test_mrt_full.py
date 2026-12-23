"""test_mrt_full.py — LBM3D BGK/MRT 碰撞模型的初始化与推进。

判据类型（报告 §28.2/§28.9）：本模块现为 **(c) 矩矩阵自洽 + (b) 周期盒质量/动量
守恒 + (a) 剪切衰减幅值窗**；旧版只有 (f)「不 NaN」。

更正记录（§28.9 第一条，旧结论按台账准则 7 保留）：旧夹具**只调
`static_init_kernel()`**——那个 kernel 仅写格子常数（e19/w19/e7/w7，
`_initialize.py:117-135`），从不播种分布；播种在 `init_kernel()`/
`init_simulation()` 里（`_initialize.py:296`）。于是 f≡0，一步后 ρ 塌到
`tol=1e-8` 地板，而旧断言口径是 `isfinite` 与 `rho.min() > 0`（1e-8 也满足）
⇒ **两条 MRT 腿跑在已经死掉的场上而恒绿**。实测（`scripts/experiments/mrt3d_static_init_collapse_control.py`，
5 个对照腿）：`sum(rho)` 1→1e-08（BGK 与 MRT **同样塌**、米制与格子单位**同样塌**），
`|M19|` 绝对和 = **0.000e+00**（矩阵未播种）。这不是「MRT 守恒完美」，是没跑。

本轮处置：①所有步进腿改走文档路径 `init_simulation()`（= `init_python()` 播
MRT 矩阵 + `init_kernel()` 播种分布）；②加**活场自检**（mean(ρ)≈1，死场报
1e-8 即红）与均匀静止场的守恒/不动点门；③MRT 加 `invM19 @ M19 = I` 自洽腿
（未播种时 |M19|=0 即红）；④加一条真驱动的周期剪切衰减腿（BGK 与 MRT 各自
对解析 `exp(−ν k² t)` 的幅值窗 + 两模型互等 parity）——旧模块里 BGK 与 MRT
两条腿在数值上完全不可区分，因为它们都没让碰撞算子做过功。

MRT 的两条初始化陷阱（本轮实测确认，写进夹具以防复发）：① `M19`/`invM19` 只在
`init_python()` 播种（`_evolution.py:50-52` ← `_initialize.py:59`）；②
`s_mrt_D3Q19` 在 `__init__` 里按当时 `visco` 烤死，`setup_mrt_rates()` 的 auto
分支又被 `s_mrt_D3Q19[2] != 0` 跳过（`_evolution.py:73`），只有
`set_viscosity()`（`_io.py:118-131`）会重烤 ⇒ 改粘度必须走 `set_viscosity`。

道次：前 9 条（初始化 + 活场/守恒/不动点/矩自洽）在**默认道**（缓存热时整组
26.2 s，冷跑 720 s = 首编译费）；`TestCollisionModelDrivenDecay` 的 3 条幅值/互等腿
标 **slow**，因为它付的是**每步真实推进费而非编译费**——16³×400 步实测
BGK 112 s / MRT 183 s / parity 344 s（合计 639 s），冷跑 628 s ⇒ 离线缓存对其无效，
成本 = ~0.28-0.46 s/步的 host+kernel 启动开销。全量 = `-m "slow or not slow"`。
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.flow

# 剪切衰减腿（16³ 格、ν_lu=0.02、A_lu=1e-3、400 步）实测读数 —— 见 §28.9：
#   幅值/解析比：n=1 两模型同 0.9776（快模投影损失，模型无关的一次性瞬态），
#   n=20/100/200 = 0.9897/0.9884/0.9824 (BGK)、0.9908/0.9905/0.9837 (MRT)，
#   n=400 = 0.9728 (BGK) / 0.9759 (MRT) ⇒ 两模型终值差 0.31 %。
#   Σρ 相对漂移 ≤ 1.12e-05，|Σρu_x| ≤ 3.2e-05（零均值模，目标 0）。
_AMP_WINDOW = (0.95, 1.02)
_PARITY_TOL = 0.01
_SUM_RHO_TOL = 5e-5
_PX_TOL = 1e-4
_SHEAR_STEPS = 400


def _solver(model, streaming, name, nx=10, dx=0.01, dt=0.001, nu=None):
    """构造并**正确初始化**（init_simulation）的 LBM3D 求解器。"""
    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC_FLOW

    s = LBM3DSolver(
        X=nx * dx,
        Y=nx * dx,
        Z=nx * dx,
        dx=dx,
        dt=dt,
        name=name,
        isThermal=False,
        isChemical=False,
        streaming_model=streaming,
        collision_model=model,
    )
    if nu is not None:
        s.set_viscosity(nu)
    s.init_simulation()
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    return s


def _check_alive_and_conserving(s, sum0, cells, steps):
    """活场 + 守恒 + 均匀静止不动点三合一门（本轮新建，取代 isfinite）。"""
    from LBM.util.flag import COLLISION_MODEL

    for _ in range(steps):
        s.step()
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    mean0 = sum0 / cells
    # 活场自检：未播种的场一步后每格塌到 tol=1e-8（§28.9），死场在此即红。
    assert abs(float(rho.mean()) - mean0) < 1e-4 * mean0, (
        f"rho mean = {rho.mean():.3e} vs seeded {mean0:.3e} — field is dead "
        "(distributions never seeded; see §28.9)"
    )
    assert np.all(np.isfinite(rho)) and np.all(np.isfinite(v))
    # (b) 周期盒质量守恒
    assert abs(float(rho.sum()) - sum0) / sum0 < _SUM_RHO_TOL, (
        f"mass drift {abs(float(rho.sum()) - sum0) / sum0:.3e}"
    )
    # (e) 均匀静止场是精确不动点：无梯度即无速度、无密度起伏
    assert np.ptp(rho) < 1e-5, f"uniform rest state developed ptp={np.ptp(rho):.3e}"
    assert np.abs(v).max() < 1e-6, f"spurious velocity |v|max={np.abs(v).max():.3e}"
    if s.collision_model == COLLISION_MODEL.MRT:
        assert float(np.abs(s.M19.to_numpy()).sum()) > 1e2, "M19 not seeded"


class TestLBM3D_BGK:
    """LBM3D BGK 碰撞模型——初始化与推进。"""

    def test_bgk_init(self):
        from LBM.LBM3D import LBM3DSolver
        from LBM.util.flag import COLLISION_MODEL

        solver = LBM3DSolver(
            X=0.1,
            Y=0.1,
            Z=0.1,
            dx=0.01,
            dt=0.001,
            isThermal=False,
            isChemical=False,
            collision_model=COLLISION_MODEL.BGK,
        )
        assert solver.collision_model == COLLISION_MODEL.BGK

    @pytest.mark.parametrize("streaming", ["AB", "AA"], indirect=False)
    def test_bgk_step(self, streaming):
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

        st = getattr(STREAMING_MODEL, streaming)
        solver = _solver(COLLISION_MODEL.BGK, st, f"mrtfull_bgk1_{streaming}")
        rho0 = solver.rho.to_numpy()
        _check_alive_and_conserving(solver, float(rho0.sum()), rho0.size, 1)

    def test_bgk_multi_step(self):
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

        solver = _solver(COLLISION_MODEL.BGK, STREAMING_MODEL.AB, "mrtfull_bgk10")
        rho0 = solver.rho.to_numpy()
        _check_alive_and_conserving(solver, float(rho0.sum()), rho0.size, 10)


class TestLBM3D_MRT:
    """LBM3D MRT 碰撞模型——初始化与推进。"""

    def test_mrt_init(self):
        from LBM.LBM3D import LBM3DSolver
        from LBM.util.flag import COLLISION_MODEL

        solver = LBM3DSolver(
            X=0.1,
            Y=0.1,
            Z=0.1,
            dx=0.01,
            dt=0.001,
            isThermal=False,
            isChemical=False,
            collision_model=COLLISION_MODEL.MRT,
        )
        assert solver.collision_model == COLLISION_MODEL.MRT
        assert solver.s_mrt_D3Q19 is not None

    def test_mrt_matrices_self_inverse(self):
        """(c) 矩空间自洽：`invM19 @ M19 = I`。未播种时 |M19|=0 → 本腿即红
        （旧模块把这条漏成了「完美守恒」的死场）。"""
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

        solver = _solver(COLLISION_MODEL.MRT, STREAMING_MODEL.AB, "mrtfull_m19")
        M = solver.M19.to_numpy()
        Mi = solver.invM19.to_numpy()
        assert np.abs(M).sum() > 1e2, f"M19 not seeded (|M19|={np.abs(M).sum():.3e})"
        err = float(np.abs(Mi @ M - np.eye(19)).max())
        assert err < 1e-6, f"invM19 @ M19 deviates from I by {err:.3e}"

    @pytest.mark.parametrize("streaming", ["AB", "AA"], indirect=False)
    def test_mrt_step(self, streaming):
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

        st = getattr(STREAMING_MODEL, streaming)
        solver = _solver(COLLISION_MODEL.MRT, st, f"mrtfull_mrt1_{streaming}")
        rho0 = solver.rho.to_numpy()
        _check_alive_and_conserving(solver, float(rho0.sum()), rho0.size, 1)

    def test_mrt_multi_step(self):
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

        solver = _solver(COLLISION_MODEL.MRT, STREAMING_MODEL.AB, "mrtfull_mrt10")
        rho0 = solver.rho.to_numpy()
        _check_alive_and_conserving(solver, float(rho0.sum()), rho0.size, 10)


def _run_shear_decay(model, nu_lu=0.02, amplitude=1e-3, steps=_SHEAR_STEPS, n=16):
    """周期盒剪切模 u_x = A·sin(2πy/L) 的衰减：返回 (n, 幅值/解析比) 轨迹。

    dx = dt = 1（纯格子单位）——`set_viscosity` 的名义参数是物理 ν
    （`_io.py:120` 做 `ν_lu = ν·dt/dx²`），取 dx=dt=1 时两者同数，单位口径
    不参与判据。解析 = `exp(−ν_lu k² t)`（Navier-Stokes 精确解，t 以步计）。
    """
    from LBM.util.flag import STREAMING_MODEL

    s = _solver(model, STREAMING_MODEL.AB, f"mrtfull_shear_{model.name}",
                nx=n, dx=1.0, dt=1.0, nu=nu_lu)
    k = 2.0 * np.pi / n
    prof = amplitude * np.sin(k * np.arange(n))
    ux = np.broadcast_to(prof[None, :, None], (n, n, n))
    proto = s.v.to_numpy()  # 借用场自身 dtype（f32/f64 由 ti.init 决定）
    s.v.from_numpy(np.stack([ux, np.zeros_like(ux), np.zeros_like(ux)], axis=-1).astype(
        proto.dtype
    ))
    s.rho.fill(1.0)
    s.init_kernel()  # 用刚写入的 rho/v 重播分布
    trace = {}
    prev = None
    for step in range(1, steps + 1):
        s.step()
        if step not in (1, 20, 100, 200, steps):
            continue
        rho = s.rho.to_numpy()
        vel = s.v.to_numpy()
        peak = float(vel[..., 0].max())
        exact = amplitude * np.exp(-nu_lu * k * k * step)
        trace[step] = peak / exact
        # (b) 零均值剪切模：总 x 动量守恒于 0
        px = float((rho * vel[..., 0]).sum())
        assert abs(px) < _PX_TOL, f"step {step}: |Σρu_x| = {abs(px):.3e}"
        assert abs(float(rho.sum()) - n**3) / n**3 < _SUM_RHO_TOL, (
            f"step {step}: mass drift"
        )
        assert np.isfinite(peak) and peak > 0.0, f"step {step}: decay died"
        if prev is not None and step > 1:
            assert peak < prev, f"step {step}: amplitude grew {prev:.3e}→{peak:.3e}"
        prev = peak
    return trace


class TestCollisionModelDrivenDecay:
    """真驱动腿：剪切模衰减。旧模块里 BGK 与 MRT 两条腿没有任何可区分内容。

    道次 = ``slow``：本仓 LBM3D 的耗时几乎全在**每次构造求解器后首步的 LLVM 编译**
    （本机 16³ 的 MRT fused kernel ≈ 200 s/实例，与 Taichi 离线缓存无关——见
    报告 §28.8 的计时表），三条腿各建一个 16³ 实例 ⇒ 默认道不该为幅值门付这笔钱
    （与 ``test_lbm3d_vv_ladder.py`` 全部幅值门标 slow 同口径）。前 9 条反「假绿」腿
    （活场 / Σρ / 均匀不动点 / 矩矩阵自洽）留在默认道。
    """

    pytestmark = pytest.mark.slow

    @pytest.mark.parametrize("model_name", ["BGK", "MRT"])
    def test_shear_decay_matches_analytic(self, model_name):
        from LBM.util.flag import COLLISION_MODEL

        model = getattr(COLLISION_MODEL, model_name)
        trace = _run_shear_decay(model)
        for step, ratio in trace.items():
            lo, hi = _AMP_WINDOW
            assert lo < ratio < hi, (
                f"{model_name}: amplitude/exact = {ratio:.4f} at step {step} "
                f"outside {(lo, hi)}"
            )

    def test_bgk_mrt_parity(self):
        """(d) 两碰撞模型互等：终值幅值比之差 ≪ 幅值误差本身。"""
        from LBM.util.flag import COLLISION_MODEL

        bgk = _run_shear_decay(COLLISION_MODEL.BGK)[_SHEAR_STEPS]
        mrt = _run_shear_decay(COLLISION_MODEL.MRT)[_SHEAR_STEPS]
        assert abs(bgk - mrt) < _PARITY_TOL, (
            f"BGK {bgk:.4f} vs MRT {mrt:.4f} terminal amplitude ratio differ"
        )
