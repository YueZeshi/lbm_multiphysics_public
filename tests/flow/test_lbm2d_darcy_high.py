"""test_lbm2d_darcy_high.py — 2D AB 流式 DARCY_HIGH 大 Darcy 隐式阻力验收。

镜像 3D 的同名门 ``tests/flow/test_lbm3d_darcy_high.py``（R13 三格式同一道算术：
2D 与 3D 的 ``darcy_force`` DARCY_HIGH 分支逐字同式，只差维度）。

机制：阻力全部经 Guo 力通道隐式注入（``LBM2D/_flow.py::darcy_force`` 的
DARCY_HIGH 分支，在梯形中点速度 ``v + F_ext/2`` 处取值
``F_drag = −rate·u*/(1+rate/2)``，``rate = eps·ν·coef``）——逐步放大因子
``(1−rate/2)/(1+rate/2) ≤ 1``，任意 coef 无条件稳定；显式 ``−rate·v`` 力不参与；
恢复修正（``ab_macro_flow`` / ``_fp_porous``）对 DARCY_HIGH 无分支——动量移除
只走力通道，由构造防双计数（R27）。

验收项（与 3D 逐条对齐）：
1. 稳定性：coef 6e4 LU（显式 darcy 档 step 6 爆掉的值）50 步全程有限且有界；
2. 稳定性极限：coef 8e8 LU 也须有限；
3. 终端 Darcy 速度：u = F_ext/(eps·ν·coef)（±5%）；
4. 小 coef 等价性：rate≪1 时隐式（darcy-high）与显式（darcy）轨迹一致（<2%）；
5. 质量守恒：阻力为纯动量汇，rho 总量漂移 <1e-3；
6. config 接线：porousModel: darcy-high 经 build_case → run_case 全路径跑通；
7. 不静默降级：非 AB 流式（SLBM）显式拒绝；
8. checkpoint 往返：poro_model=DARCY_HIGH 存取。

LU 网格（dx=dt=1）→ set_poro_Darcy_high 的 dx² 缩放 ≡ 1，coef 即 LU 值。
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.flow]

NX, NY = 12, 8
EPS = 0.5  # 均匀多孔床孔隙率（solid = 1−eps）


def _make_solver(nu_lu, coef, fx, *, darcy_high=True, steps=0, collision=None,
                 streaming=None):
    """周期盒 + 均匀多孔床 + x 向体积力，跑 steps 步返回 solver。"""
    import taichi as ti

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    s = LBM2DSolver(
        float(NX), float(NY), 1.0, 1.0, 1.0, "darcy_high_2d",
        isThermal=False, isChemical=False, isPoro=True,
        collision_model=collision or COLLISION_MODEL.BGK,
        streaming_model=streaming or STREAMING_MODEL.AB,
    )
    for face in range(4):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_viscosity(nu_lu)
    mask = np.ones((NX, NY, 1), dtype=np.float32)
    if darcy_high:
        s.set_poro_Darcy_high(mask, coef)
    else:
        s.set_poro_Darcy(mask, coef)
    s.ext_f[None] = ti.Vector([fx, 0.0, 0.0])
    s.init_simulation()
    # 均匀多孔床：init 后再填 solid（setter 只写 coefDarcy，局部孔隙率运行时取自
    # solid 场——与 3D 门的 _make_solver 同序）
    s.solid.fill(1.0 - EPS)
    for _ in range(steps):
        s.step()
    return s


class TestDarcyHighStability:
    """验收①：coef 6e4 LU（原 darcy 显式档 step 6 爆掉）50 步全程有限。"""

    def test_coef_6e4_finite_50_steps(self):
        nu_lu, coef, fx = 0.1, 6e4, 1e-4
        s = _make_solver(nu_lu, coef, fx)
        for n in range(50):
            s.step()
            if n % 5 == 4:
                v = s.v.to_numpy()
                rho = s.rho.to_numpy()
                assert np.all(np.isfinite(v)), f"NaN in velocity at step {n + 1}"
                assert np.all(np.isfinite(rho)), f"NaN in rho at step {n + 1}"
                assert abs(v).max() < 1e-5, (
                    f"velocity transient at step {n + 1}: max|u|={abs(v).max():.3e} "
                    "(隐式处理应全程有界且 ≈ F_ext/(eps·ν·coef) 量级)"
                )

    def test_mrt_collision_finite(self):
        """AB+MRT 也在准入集里（力通道全力/无偏移）：同一 coef 下须有界。

        MRT 的 Guo 源是「全力、无速度偏移」，BGK 是「feq 偏移 + 梯形权重」；
        两者的净动量注入都是 F，隐式闭包 u = F_ext/rate 不变（实测 max|u| 与
        BGK 同量级），但单缓冲/偏移差异只在 AB 双缓冲下测过，故仍只放行 AB。
        """
        from LBM.util.flag import COLLISION_MODEL

        s = _make_solver(0.1, 6e4, 1e-4, steps=50,
                         collision=COLLISION_MODEL.MRT)
        v = s.v.to_numpy()
        assert np.all(np.isfinite(v)), "NaN in velocity under AB+MRT darcy-high"
        assert np.abs(v).max() < 1e-5, (
            f"max|u|={np.abs(v).max():.3e} — MRT 通道未被隐式阻力钳住"
        )

    def test_coef_8e8_finite(self):
        """Park 忠实值 ε/Bw=8e14 m⁻² → 8e8 LU 也须稳定（显式档远在界外）。"""
        s = _make_solver(0.1, 8e8, 1e-4, steps=20)
        v = s.v.to_numpy()
        rho = s.rho.to_numpy()
        assert np.all(np.isfinite(v)), "NaN in velocity at coef 8e8"
        assert np.all(np.isfinite(rho)), "NaN in rho at coef 8e8"


class TestDarcyHighTerminalVelocity:
    """验收②：稳态动量闭合 u = F_ext/(eps·ν·coef)（±5%）。

    rate = eps·ν·coef = 1.0 → 逐步放大因子 1/3，~10 步收敛；稳态
    u_term = F_ext/rate 与 Guo margin / ρ 无关（阻力与驱动力走同一力通道）。
    """

    def test_terminal_velocity(self):
        nu_lu, coef, fx = 0.1, 20.0, 1e-3
        s = _make_solver(nu_lu, coef, fx, steps=500)
        v = s.v.to_numpy()
        assert np.all(np.isfinite(v)), "NaN in velocity field"
        u = float(v[..., 0].mean())
        u_ana = fx / (EPS * nu_lu * coef)
        rel = abs(u - u_ana) / u_ana
        assert rel < 0.05, (
            f"u={u:.6e} vs Darcy closure F_ext/(eps·ν·coef)={u_ana:.6e} ({rel:.2%})"
        )


class TestDarcyHighSmallCoefEquivalence:
    """验收③：rate≪1 时隐式（darcy-high）与显式（darcy）一致（<2%）。

    coef=1e2、ν=1e-4、eps=0.5 → rate=5e-3；两格式的理论差 ≈ rate/2 ≈ 0.3%
    （隐式力在梯形中点取值 vs 显式在 vⁿ 取值的 O(rate) 起点差）。
    """

    def test_small_coef_matches_explicit_darcy(self):
        nu_lu, coef, fx = 1e-4, 1e2, 1e-3
        v_e = _make_solver(nu_lu, coef, fx, darcy_high=False, steps=30).v.to_numpy()
        v_h = _make_solver(nu_lu, coef, fx, darcy_high=True, steps=30).v.to_numpy()
        assert np.all(np.isfinite(v_e)) and np.all(np.isfinite(v_h))
        denom = max(np.abs(v_e).max(), 1e-30)
        rel = float(np.abs(v_h - v_e).max() / denom)
        assert rel < 0.02, (
            f"max relative field difference {rel:.2%} at rate={EPS * nu_lu * coef:.4f} "
            "(低 rate 时隐式/显式两格式应一致)"
        )


class TestDarcyHighMassConservation:
    """验收④：阻力为纯动量汇（Guo 力零和注入、无 drho），质量守恒由构造保证。"""

    def test_rho_drift_high_coef(self):
        s = _make_solver(0.1, 6e4, 1e-4, steps=20)
        rho = s.rho.to_numpy()
        n_cells = rho.size
        drift = abs(rho.sum() - n_cells) / n_cells
        assert drift < 1e-3, f"total rho drift {drift:.3e} after 20 steps at coef 6e4"


class TestDarcyHighConfigWiring:
    """验收⑤：porousModel: darcy-high 经 build_case → run_case 全路径跑通。"""

    def test_config_path_runs(self, tmp_path, monkeypatch):
        from LBM.app import run_case
        from LBM.config._case_factory import build_case
        from LBM.config._config_validator import validate_config
        from LBM.util.flag import PORO_MODEL

        monkeypatch.chdir(tmp_path)
        cfg = build_case(
            dim=2, nx=10, ny=8, dx=1.0, dt=1.0,
            name="darcy_high_config_2d", porous_media=True,
            viscosity=0.1, body_force=[1e-3, 0.0, 0.0],
            geometry={"bed": {"type": "box", "size": [10.0, 8.0, 1.0],
                              "center": [5.0, 4.0, 0.5]}},
            bc=dict.fromkeys(("left", "right", "down", "up"), "periodic"),
        )
        solid = cfg["initialCondition"]["solid"]["solid1"]
        solid["porousModel"] = "darcy-high"
        solid["darcy"] = 6e4
        assert validate_config(cfg, dim=2) == 0

        lb = run_case(cfg, steps=10)
        assert lb.poro_model == PORO_MODEL.DARCY_HIGH
        coef = lb.coefDarcy.to_numpy()
        assert coef.max() == pytest.approx(6e4, rel=1e-5), (
            f"coefDarcy not written through set path: max={coef.max()}"
        )
        assert np.all(np.isfinite(lb.v.to_numpy())), "NaN in velocity after config run"
        assert np.all(np.isfinite(lb.rho.to_numpy())), "NaN in rho after config run"
        # 床内（solid∈(0,1)）格的阻力确实参与：速度远小于无阻力自由加速值
        # （10 步 × F=1e-3 ≈ 1e-2），被 rate=0.5·0.1·6e4=3000 的隐式阻力钳住
        porous_speed = np.abs(lb.v.to_numpy()).max()
        assert porous_speed < 1e-3, (
            f"max|u|={porous_speed:.3e} — 阻力未生效（poro_model 接线断裂签名）"
        )

    def test_config_rejects_non_ab_streaming(self):
        """不静默降级：solid.porousModel: darcy-high + 非 AB → 显式拒绝。"""
        from LBM.app import run_case
        from LBM.config._case_factory import build_case

        cfg = build_case(
            dim=2, nx=10, ny=8, dx=1.0, dt=1.0,
            name="darcy_high_slbm_2d", porous_media=True,
            streaming="slbm", viscosity=0.1,
            geometry={"bed": {"type": "box", "size": [10.0, 8.0, 1.0],
                              "center": [5.0, 4.0, 0.5]}},
            bc=dict.fromkeys(("left", "right", "down", "up"), "periodic"),
        )
        solid = cfg["initialCondition"]["solid"]["solid1"]
        solid["porousModel"] = "darcy-high"
        solid["darcy"] = 6e4

        with pytest.raises(NotImplementedError, match="set_poro_Darcy_high"):
            run_case(cfg, steps=1)


class TestDarcyHighCheckpoint:
    """checkpoint 往返：poro_model=DARCY_HIGH 存取 + 校验放行。"""

    def test_roundtrip_restores_poro_model(self, tmp_path, monkeypatch):
        import logging

        from LBM.LBM2D import LBM2DSolver
        from LBM.util.flag import BC_FLOW, PORO_MODEL, STREAMING_MODEL

        monkeypatch.chdir(tmp_path)
        s = _make_solver(0.1, 6e4, 1e-4, steps=3)
        path = s.export_checkpoint(str(tmp_path / "ckpt"))

        s2 = LBM2DSolver(
            float(NX), float(NY), 1.0, 1.0, 1.0, "darcy_high_ckpt_2d",
            isThermal=False, isChemical=False, isPoro=True,
            streaming_model=STREAMING_MODEL.AB,
        )
        for face in range(4):
            s2.set_BC(face, BC_FLOW.periodic)
        s2.set_viscosity(0.1)
        s2.import_checkpoint(path, None, logging.getLogger("darcy_high_ckpt_2d"))
        assert s2.poro_model == PORO_MODEL.DARCY_HIGH, (
            "checkpoint poro_model=3 must restore to DARCY_HIGH"
        )
        assert float(np.max(s2.coefDarcy.to_numpy())) == pytest.approx(6e4, rel=1e-5)


class TestDarcyHighStreamingAdmission:
    """验收⑨：隐式档的准入只有 SLBM 被拒（AA/ET 与 AB 同一力通道）。

    AA/ET 的单缓冲折返调用的是同一个 ``force(i)``，净动量注入同样是「全力」，
    所以隐式闭包与 AB 同式。判据选在**显式档必爆**的档位：rate = ε·ν·coef = 10
    （显式逐步因子 1−rate = −9），而 u = F/rate = 1e-4 远高于 f32 相消地板
    （Σe·f 的绝对分辨率 ~6e-9），既能判真假又不会被舍入吃掉。

    前的 K = 1e5 档（rate 1875，u = 5.3e-8）落在相消噪声里，且瞬态因子
    −0.9989 需要 ~1e4 步才收敛 —— 那一档**不可判**，不是证据。
    """

    @pytest.mark.parametrize(
        "streaming", ["AB", "AA", "ET"]
    )
    def test_implicit_closure_at_rate_ten(self, streaming):
        from LBM.util.flag import STREAMING_MODEL

        nu_lu, fx = 0.1, 1e-3
        coef = 10.0 / (EPS * nu_lu)          # rate = eps*nu*coef = 10
        s = _make_solver(
            nu_lu, coef, fx, steps=400,
            streaming=getattr(STREAMING_MODEL, streaming),
        )
        u = float(np.mean(s.v.to_numpy()[..., 0]))
        u_ana = fx / (EPS * nu_lu * coef)
        assert np.all(np.isfinite(s.v.to_numpy())), f"{streaming}: NaN"
        assert abs(u / u_ana - 1.0) < 0.02, (
            f"{streaming}: u={u:.6e} vs implicit closure {u_ana:.6e} "
            f"({u / u_ana - 1:+.2%}); the explicit lane would run at |1-rate| = 9"
        )
