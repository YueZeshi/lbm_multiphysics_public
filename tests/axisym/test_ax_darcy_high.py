"""test_ax_darcy_high.py — ax 的 ``porousMedia.model: darcy-high`` 验收门（）。

**这个键在 ax 上是什么意思**：不是 3D 那条 Guo 力通道隐式分支的逐字移植。
逐行读过两边之后：ax 的**默认**阻力已经实现 3D DARCY_HIGH 同一个 Padé 映射
``(1-beta/2)/(1+beta/2)``，所以移植是 no-op 甚至回归。ax 真正缺的是它自己那两件事
——轴行密度塌陷 + 阻力速度口径（A22）。因此 ax 的 ``darcy-high`` =
**A22 导出阻力速度（dragSeedCompensation）⊕ 精确指数积分（darcyExactIntegrator）**
这条组合道，由 ``set_poro_Darcy_high`` / ``arm_darcy_high_lane`` 一次性装配
（半装配 = 静默降级，正是本文件要挡的东西）。

**判据全部由实测钉出（不是拟合门槛）**，台架 = ``ax_darcy_range_oracle.py`` 的
同一把尺子（nr=16, nz=8, EPS=0.8, NU_LU=0.2, ACCEL=2e-5, 3000…4000 步），
所以本文件的读数可以直接和
``tests/axisym/strict/test_guo2009_porous_darcy_range.py`` 的表对照：

  lamR   道        有限   rho 区间        umax      L2 %
  0.05  default    True   1.0000-1.0000  5.130e-3  0.447
  0.05  darcy-high True   1.0000-1.0000  5.131e-3  0.450   ← 生产窗口只差 0.02 %
  0.20  default    True   1.0000-1.0000  5.094e-3  0.433
  0.20  darcy-high True   1.0000-1.0000  5.093e-3  0.431
  1.00  default    True   0.9981-0.9994  4.311e-3  0.425
  1.00  darcy-high True   1.0000-1.0000  4.313e-3  0.443
  3.00  default    True   0.9801-0.9917  1.789e-3  0.940
  3.00  darcy-high True   1.0000-1.0000  1.811e-3  0.603
  10.0  default    True   0.7810-0.9101  1.794e-4 12.719   ← rho 塌陷 + 剖面失控
  10.0  darcy-high True   1.0000-1.0000  2.045e-4  2.277   ← 塞流解析值 2.048e-4
  30.0  default    FALSE  0/0           nan      nan      ← 台账 A22：NaN
  30.0  darcy-high True   1.0000-1.0000  2.277e-5  4.704   ← 塞流解析值 2.276e-5

三条顺带更正/坐实（都写在这里，免得下一轮拿旧记载说事）：
  * **质量账 P7 的「seed 翻成质量源」不成立于本组合**：seed ⊕ expint 在 λR=10 上
    ρ̄ ≡ 1.0000（质量精确闭合）。旧读数（M 0.965→0.513 汇 / 1.044→1.623 源）量的是
    **单独** seed 与**单独** expint，不是组合 ⇒ 闭合来自**组合**，不是任一单独钩子。
  * 终端幅值对得上 ``u = eps*g/beta = g/(nu*Dc)``（eps 在 ax 上约掉：``a *= eps``
    先于分裂做，subagent 规格 §6.2）：λR=10 差 0.15 %，λR=30 差 0.04 %。
  * λR=30 的 L2 = 4.7 % 是**分辨率**（塞流边界层在 nr=16 上不到一格），不是缺陷 ——
    该档只钉有限性与幅值闭合，不钉 L2。

道次：本模块整体 ``slow``。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.slow

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "ax_darcy_range_oracle", _ROOT / "scripts" / "experiments" / "ax_darcy_range_oracle.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

NR = 16
STEPS = 3000

from LBM.util.flag import PORO_MODEL  # noqa: E402  (after taichi import below)

# λR at which the DEFAULT lane is registered broken (台账 A22)
LAM_COLLAPSE = 10.0   # rho collapse to 0.78, profile L2 12.7 %
LAM_NAN = 30.0        # default NaN
LAM_PRODUCTION = 0.2  # low-Darcy end of the production pyrolysis window


def _run(lam_r: float, lane: str, steps: int = STEPS):
    """Run one leg of the given lane ('default' | 'darcy-high')."""
    beta = bench.beta_for(lam_r, NR)
    darcy_lu = beta / (bench.EPS * bench.NU_LU)
    out = bench.run_lattice(
        NR, darcy_lu, steps=steps,
        drag_seed_compensation=(lane == "darcy-high"),
        darcy_exact_integrator=(lane == "darcy-high"),
    )
    _, exact = bench.brinkman(NR, bench.EPS, bench.NU_LU, beta, bench.ACCEL)
    l2 = float(np.linalg.norm(out["profile"] - exact) / np.linalg.norm(exact))
    # asymptotic plug reference: u = eps*g/beta = g/(nu*Dc) (eps cancels on ax)
    plug = bench.EPS * bench.ACCEL / beta
    return out, l2, plug


def _mass(out) -> float:
    """Ring-weighted mass ledger M = 2*sum_r(r*rho_bar)/nr^2 (bench convention)."""
    return float(out["rho_mean"])


# ---------------------------------------------------------------- 高阻力端


def test_lane_is_finite_where_the_default_lane_nans():
    """The promise: at λR=30 the default lane NaNs (台账 A22); this one must not."""
    out, _, plug = _run(LAM_NAN, "darcy-high")
    assert out["finite"], "darcy-high went non-finite in the band the default lane NaNs in"
    assert np.isfinite(out["profile"]).all()


def test_plug_amplitude_closes_on_the_analytic_terminal():
    """Amplitude, not profile L2: at λR=30 the plug's boundary layer is thinner
    than one cell at nr=16, so L2 there measures resolution (4.7 %), while the
    amplitude is still a clean closure check (0.04 % measured)."""
    out, _, plug = _run(LAM_NAN, "darcy-high")
    umax = float(np.abs(out["profile"]).max())
    assert abs(umax - plug) / plug < 0.02, (
        f"plug amplitude {umax:.4e} vs analytic {plug:.4e} "
        f"({abs(umax - plug) / plug:.2%})"
    )


def test_density_collapse_leg_is_cured():
    """λR=10: the default lane's rho collapse (0.781) is the A22 mechanism."""
    out, _, _ = _run(LAM_COLLAPSE, "darcy-high")
    assert 0.9 < out["rho_min"] and out["rho_max"] < 1.05, (
        f"rho still collapsed to [{out['rho_min']:.3f}, {out['rho_max']:.3f}]"
    )


def test_mass_ledger_closes_in_the_collapsed_band():
    """Ring-weighted mass closes exactly in the composition.

    Correction to the recorded P7 note: seed ALONE reads as a mass SOURCE
    (1.044 -> 1.623); the seed + exact-integrator COMPOSITE closes (1.0000
    measured).  Pinning the composition is the point.
    """
    out, _, _ = _run(LAM_COLLAPSE, "darcy-high")
    assert abs(_mass(out) - 1.0) < 1e-3, f"mass ledger M = {_mass(out):.5f}"


def test_profile_error_beats_the_default_lane_in_the_collapsed_band():
    """λR=10: default 12.7 % -> this lane 2.3 % measured; pin an absolute band
    AND require it to beat the default, so the leg cannot pass by being merely
    finite."""
    out_hi, l2_hi, _ = _run(LAM_COLLAPSE, "darcy-high")
    _, l2_def, _ = _run(LAM_COLLAPSE, "default")
    assert l2_hi < 0.05, f"profile L2 = {l2_hi:.3%} (default {l2_def:.3%})"
    assert l2_hi < l2_def, (
        f"lane did not improve on the default: {l2_hi:.3%} vs {l2_def:.3%}"
    )


# ---------------------------------------------------------------- 低阻力端


def test_low_darcy_window_is_only_perturbed():
    """λR=0.2 (production-window end): the lane must be a small perturbation,
    not a rewrite — amplitude within 2 %, and its own L2 stays inside the
    production-grade band (<1 %)."""
    out_hi, l2_hi, _ = _run(LAM_PRODUCTION, "darcy-high")
    out_def, l2_def, _ = _run(LAM_PRODUCTION, "default")
    a_hi = float(np.abs(out_hi["profile"]).max())
    a_def = float(np.abs(out_def["profile"]).max())
    assert abs(a_hi - a_def) / a_def < 0.02, (
        f"amplitude moved {abs(a_hi - a_def) / a_def:.2%} at λR={LAM_PRODUCTION}"
    )
    assert l2_hi < 0.01, f"lane L2 = {l2_hi:.3%} (default {l2_def:.3%})"


def test_density_stays_exact_in_the_production_window():
    out_hi, _, _ = _run(LAM_PRODUCTION, "darcy-high")
    assert abs(_mass(out_hi) - 1.0) < 1e-3


# ---------------------------------------------------------------- opt-in 与续算


def test_default_lane_is_untouched_until_asked():
    """The feature is opt-in: a solver nobody armed stays on the default lane,
    so every archived leg keeps its physics bit for bit."""
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import COLLISION_MODEL, PORO_MODEL, STREAMING_MODEL

    s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         isPoro=True,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    assert s.poro_model == PORO_MODEL.DARCY
    assert (s._drag_seed_compensation, s._drag_exact_expint,
            s._axis_drag_physical) == (False, False, False)


class TestCheckpointLane:
    """The lane is physics, so a restart must not silently fall back to the
    default (reflecting) lane — the defect class the 3D conflict check exists
    to stop.

    Both legs are **disk-free on purpose**: this machine's sandbox denies file
    writes inside a freshly created directory (reproducible with a bare
    ``np.savez`` into ``mkdtemp(dir=_tmp)``), so every ``tmp_path`` leg here
    errors at setup for reasons unrelated to the solver.  The export side is
    checked by capturing what ``atomic_savez`` would have written; the restore
    side by feeding ``_ckpt_load_poro`` the same payload.
    """

    LANE_KEYS = ("poro_model", "drag_lane")

    def _armed(self):
        from LBM.LBM_ax import LBM2DAxialSolver
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

        s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=8.0, nz=8, dx=1.0, dt=1.0,
                             isPoro=True,
                             streaming_model=STREAMING_MODEL.AB,
                             collision_model=COLLISION_MODEL.BGK)
        s.set_poro_Darcy_high(np.full(s.solid.shape, 0.5, dtype=np.float32), 2.0)
        return s

    @classmethod
    def _captured_payload(cls, solver):
        """Run export_checkpoint with the writer stubbed; return what it wrote."""
        import LBM.LBM_ax._io as ax_io

        captured = {}

        def fake_atomic_savez(path, **data):
            captured.update(data)
            return path

        original = ax_io.atomic_savez
        ax_io.atomic_savez = fake_atomic_savez
        try:
            # export_checkpoint builds the path itself (os.path.join + basename);
            # a bare name keeps that join legal while atomic_savez is stubbed, so
            # nothing ever touches the disk.
            solver.export_checkpoint(".")
        finally:
            ax_io.atomic_savez = original
        return captured

    def test_export_records_the_lane_next_to_the_coefficients(self):
        """Without the lane marker a resume silently reverts to the default
        (reflecting) map — so its presence is the contract."""
        payload = self._captured_payload(self._armed())
        for key in self.LANE_KEYS + ("coefDarcy",):
            assert key in payload, f"checkpoint payload lost {key!r}"
        assert int(payload["poro_model"][0]) == int(PORO_MODEL.DARCY_HIGH)
        assert list(payload["drag_lane"]) == [1, 1, 0]

    def test_restore_accepts_the_same_lane_and_refuses_a_different_one(self):
        payload = self._captured_payload(self._armed())

        class _Ckpt(dict):
            def __contains__(self, k):
                return k in payload

            def __getitem__(self, k):
                return payload[k]

        ckpt = _Ckpt()

        same = self._armed()
        same._ckpt_load_poro(ckpt)                     # no raise
        assert (same._drag_seed_compensation, same._drag_exact_expint,
                same._axis_drag_physical) == (True, True, False)

        from LBM.LBM_ax import LBM2DAxialSolver
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

        other = LBM2DAxialSolver(Lx=float(NR - 1), Ly=8.0, nz=8, dx=1.0, dt=1.0,
                                 isPoro=True,
                                 streaming_model=STREAMING_MODEL.AB,
                                 collision_model=COLLISION_MODEL.BGK)
        with pytest.raises(ValueError, match="drag lane"):
            other._ckpt_load_poro(ckpt)

    def test_legacy_archive_without_markers_warns_and_keeps_the_default(self):
        """Pre- archives carry only the coefficient fields; they can only
        predate darcy-high (it raised on ax), so the default lane is the right
        answer and it must be said out loud, not silently assumed."""
        import logging

        from LBM.LBM_ax import LBM2DAxialSolver
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

        legacy = {
            "coefDarcy": np.zeros(self._armed().solid.shape, dtype=np.float32),
            "coefForchheimer": np.zeros(self._armed().solid.shape, dtype=np.float32),
        }

        class _Ckpt(dict):
            def __contains__(self, k):
                return k in legacy

            def __getitem__(self, k):
                return legacy[k]

        s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=8.0, nz=8, dx=1.0, dt=1.0,
                             isPoro=True,
                             streaming_model=STREAMING_MODEL.AB,
                             collision_model=COLLISION_MODEL.BGK)
        caplog = logging.getLogger("LBM.LBM_ax._io")
        recs = []
        handler = logging.Handler()
        handler.emit = recs.append
        caplog.addHandler(handler)
        try:
            s._ckpt_load_poro(_Ckpt())
        finally:
            caplog.removeHandler(handler)
        assert any("drag-lane marker" in r.getMessage() for r in recs), (
            "restoring a marker-less archive must warn, not silently assume"
        )
        assert (s._drag_seed_compensation, s._drag_exact_expint) == (False, False)
