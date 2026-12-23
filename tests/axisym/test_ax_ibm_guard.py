"""ax IBM guard — wiring canary + format rejection matrix (feat/ibm-3d-ax).

ax IBM enters the strict Guo acceleration channel (W = 1).  The remaining
non-strict paths reuse force sites the wiring deliberately does not touch, so
``enable_ibm`` must reject them loudly.  The smoke leg proves the strict channel
really consumes the marker force (f_ibm identically zero = dead channel) and
the no-slip condition holds on the meridional half-circle (a full sphere when
revolved).

⚠ **The plain leg was deleted, not repaired** — see the class
docstring below.  Plain is no longer a SELECTABLE state, so "IBM rejects plain"
is not a contract this module can express.

合力重构（环体积加权）的代数门独立成模块 ``test_ax_ibm_ring_weight.py``：
本机（Windows 原生 + Taichi 1.7.4）在同进程累积 ~9 个求解器/JIT 变体后会在
kernel launch 上 access violation，而串行 runner 每模块一个子进程 ⇒ 拆开即稳。
慢腿 ``TestAxIbmHabermanSayreSlow`` = 爬流球 Haberman-Sayre 定量对标
（粗格回归 canary，非文献精度声明）。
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
    """按文件路径加载 scripts/ 下的判决台（``scripts`` 不是包，脚本不进 CI，
    只有这里的腿会执行它们）。"""
    path = _ROOT / "scripts" / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_ax(streaming=STREAMING_MODEL.AB, collision=COLLISION_MODEL.BGK,
             nr: int = 24, nz: int = 80, nu: float = 0.02, drive: float = 2e-5):
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         streaming_model=streaming, collision_model=collision)
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    # ax ext_f 布局 = [径向, 轴向, 未使用]（_ext_acc 硬编码第三分量为 0）
    s.ext_f[None] = ti.Vector([0.0, drive, 0.0])
    # strict is unconditional now: the flow-format selector was removed, so the
    # solver is built strict and only the flow init below is format-specific.
    s.flow.init_flow_strict()
    return s


class TestAxIbmGates:
    """The rejection matrix that still exists.

    ``test_plain_rejects`` lived here until and was DELETED, not
    repaired.  It read::

        s.set_plain_flow(True)
        with pytest.raises(NotImplementedError):
            s.enable_ibm(IBM_MODEL.DIRECT_FORCING)

    which cannot work any more: ``set_plain_flow`` was turned into a raising
    stub when the plain-f Zhou (2008) format was REMOVED on, so the
    first line raises ValueError *outside* the pytest.raises block and the leg
    errors before it reaches the assertion.  That is the leg's own reading of
    the old contract, not a regression in the solver.

    Two reasons it is a deletion and not a rewrite:

    1. It asserted a state that no longer exists.  "IBM rejects plain" only
       makes sense while plain can be switched on; the removal deleted it from
       the state space entirely, so there is nothing for ``enable_ibm`` to
       reject.
    2. It added ZERO coverage.  The contract is already gated, more strictly,
       by ``test_ax_format_hygiene.py::test_plain_flow_is_gone_and_says_so``,
       which asserts the ``_plain_flow`` flag is gone AND that
       ``set_plain_flow(True)``, ``set_plain_flow(False)`` and the
       ``set_zhou2008_flow`` alias each raise ValueError matching
       "removed".  Rewriting here would have duplicated that.

    Kept below: AA and SLBM (the two non-strict streaming states that still
    exist and can actually be constructed), plus the unknown-model guard.
    """

    def test_aa_rejects(self):
        s = _make_ax(streaming=STREAMING_MODEL.AA)
        with pytest.raises(NotImplementedError):
            s.enable_ibm(IBM_MODEL.DIRECT_FORCING)

    def test_plain_flow_is_gone_and_names_the_reason(self):
        """POLARITY REVERSED: this leg used to assert that plain
        builds and that *IBM* refuses it.  The plain-f Zhou (2008) format was
        removed on -- set_plain_flow now raises unconditionally, by
        design, so a script that still asks for it must fail loudly and be told
        why.  The leg was stale (it failed on this tree before the
        develop merge too: identical code at 3634b0fe), so the red was the gate
        ageing, not a regression.  The AA refusal above still carries the
        "IBM rejects the unsupported streaming mode" contract.
        """
        s = _make_ax()
        with pytest.raises(ValueError, match="removed"):
            s.set_plain_flow(True)

    def test_slbm_rejects(self):
        """The other live non-strict streaming state (added by the merge).

        Built bare on purpose: ``_make_ax`` runs the strict-only flow init,
        which SLBM cannot serve ("SLBM is not yet supported"), so going through
        the helper would test the flow-init contract rather than this one.
        """
        ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
        s = LBM2DAxialSolver(Lx=8.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                             streaming_model=STREAMING_MODEL.SLBM)
        assert s.streaming_model == STREAMING_MODEL.SLBM
        with pytest.raises(NotImplementedError, match="ax IBM requires AB streaming"):
            s.enable_ibm(IBM_MODEL.DIRECT_FORCING)

    def test_unknown_model_rejects(self):
        s = _make_ax()
        with pytest.raises(ValueError):
            s.enable_ibm(IBM_MODEL.NONE + 99)


class TestAxIbmSmoke:
    def test_no_slip_and_live_force_channel(self):
        s = _make_ax()
        s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
        s.ibm.update_guo_factor()
        R, z_c = 5.0, 40.0
        ph = np.linspace(0.0, np.pi, 40, endpoint=False)
        pos = np.column_stack([R * np.sin(ph), z_c + R * np.cos(ph)]).astype(np.float32)
        s.ibm.set_markers(pos, np.zeros_like(pos))

        for _ in range(2000):
            s.step()
        assert np.all(np.isfinite(s.v.to_numpy())), "ax IBM smoke diverged"
        fz = float(np.sum(s.ibm.f_ibm.to_numpy()[:, :, 1]))
        assert fz != 0.0, "IBM force channel dead (f_ibm identically zero)"
        v = s.v.to_numpy()
        slip = max(float(abs(v[min(int(r), 23), int(z), 0]) + abs(v[min(int(r), 23), int(z), 1]))
                   for r, z in pos)
        # Normalize by the realized free-stream scale (field max): a dead
        # coupling leaves markers at ~1.0, a working one far below.
        u_scale = float(np.abs(v).max())
        assert u_scale > 0, "flow is identically zero — force channel dead"
        slip_norm = slip / u_scale
        assert slip_norm < 0.5, f"ax marker slip {slip_norm:.4f} (normalized) too high"

    def test_force_weight_is_one_on_strict(self):
        s = _make_ax()
        s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
        s.ibm.update_guo_factor()
        s.step()
        assert float(s.ibm._force_weight[None]) == pytest.approx(1.0)


class TestAxIbmHabermanSayreSlow:
    """定量拖曳对标（爬流球，封闭管零净通量）——粗格回归 canary，非文献精度声明。

    判据带取处 = ``scripts/experiments/ax_ibm_hs_drag.py sphere`` 的实测腿与
    报告 ```` §7：
    a=4/nr=20 → D_ibm/D_HS 1.403、D_tot/D_HS 1.183、D_tot/D_ibm 0.843；
    a=8/nr=40 → 1.317 / 1.263 / 0.959（界面绝对分辨率翻倍 ⇒ 两把尺子互证
    收拢、过预测回落，与 2D 圆柱 / 3D 圆球的粗格 φ4 同族方向一致）。
    这里只跑便宜的 a=4 腿；a=8 是报表腿（nr=40×nz=800，不进 CI）。
    """

    @pytest.mark.slow
    def test_sphere_drag_band_and_frame_validity(self):
        bench = _load_script("ax_ibm_hs_drag")
        r = bench.leg_sphere(nr=20, a=4.0, u=1e-3, nu=0.1, steps=20000,
                             spacing=1.0, sample=500)
        assert np.isfinite(r["D_ibm"]) and np.isfinite(r["D_tot"]), "HS 腿非有限"
        # 前置判据（不是假设）：远场截面通量必须回到零，否则这是
        # 「体力驱动绕球」而非 HS 的封闭管题。
        assert abs(r["U_far_over_U"]) < 5e-3, f"远场未静止：U_far/U = {r['U_far_over_U']:.2e}"
        assert 1.2 < r["ratio_ibm"] < 1.7, (
            f"D_ibm/D_HS = {r['ratio_ibm']:.4f} 出 [1.2, 1.7]——"
            "粗格 φ4 界面的既有读数族被破坏（约定/接线回归）")
        assert 1.0 < r["ratio_tot"] < 1.7, (
            f"D_tot/D_HS = {r['ratio_tot']:.4f} 出 [1.0, 1.7]——预算侧失配")
        # 两把独立尺子（标记级 vs 种群级预算）互证幅度。
        assert 0.6 < r["tot_over_ibm"] < 1.4, (
            f"D_tot/D_ibm = {r['tot_over_ibm']:.4f} 两把尺子失谐")
        # 活性自检：标记滑移必须远自由来流小，否则球在流体里滑动而非受驱。
        assert r["slip_med"] < 0.2, f"标记级滑移中位数 {r['slip_med']:.3f} 过大"
