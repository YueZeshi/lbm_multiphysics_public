"""test_pure_diffusion.py — 纯扩散求解稳定性验证。

验证无流动条件下（v=0, ext_f=0）D2Q5 标量输运的长时间稳定性。
覆盖 BGK + MRT / SPLIT + EVENODD 的组合。

物理设定：2D 方腔（40×40），周期边界。
初始中心 8×8 热斑 800K，其余 300K。无 body force。
"""

import numpy as np
import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow]

NX, NY = 40, 40
DX = 1e-3
DT = 1e-5
T_REF, T_SCALE = 300.0, 1000.0
T_HOT = 0.5  # normalized: 800K
T_COLD = 0.0  # normalized: 300K


def _run_diffusion(streaming, collision, steps=2000):
    """创建求解器 → 设置热斑 → 运行 → 返回 numpy 快照。"""
    lx, ly = NX * DX, NY * DX
    s = LBM2DSolver(
        X=lx,
        Y=ly,
        Z=1e-4,
        dx=DX,
        dt=DT,
        name=f"pd_{streaming.name[:4]}_{collision.name[:4]}",
        isThermal=True,
        isChemical=False,
        streaming_model=streaming,
        collision_model=collision,
    )
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.init_simulation()

    # 热斑初始条件：numpy → Taichi field
    shape = s.TF.S.shape
    tf_np = np.full(shape, T_COLD, dtype=np.float32)
    ts_np = np.full(shape, T_COLD, dtype=np.float32)
    c0, c1 = NX // 4, 3 * NX // 4
    tf_np[c0:c1, c0:c1, :] = T_HOT
    ts_np[c0:c1, c0:c1, :] = T_HOT
    s.TF.S.from_numpy(tf_np)
    s.TS.S.from_numpy(ts_np)

    s.init_kernel()
    for _ in range(steps):
        s.step()
    return {
        "TF": s.TF.S.to_numpy()[..., 0],
        "TS": s.TS.S.to_numpy()[..., 0],
        "steps": steps,
    }


class TestBGKSplitDiffusion:
    """BGK + SPLIT 纯扩散稳定性。"""

    def test_2000_steps_stable(self):
        r = _run_diffusion(STREAMING_MODEL.AB, COLLISION_MODEL.BGK, 2000)
        tf, ts = r["TF"], r["TS"]
        assert not np.any(np.isnan(tf)), "TF NaN"
        assert not np.any(np.isnan(ts)), "TS NaN"
        assert np.min(tf) >= 0.0, f"TF < 0: {np.min(tf):.4f}"
        assert np.max(tf) <= T_HOT * 1.01, f"TF max={np.max(tf):.4f}"
        assert np.min(ts) >= 0.0, f"TS < 0: {np.min(ts):.4f}"
        assert np.max(ts) <= T_HOT * 1.01, f"TS max={np.max(ts):.4f}"

    def test_gradient_decayed(self):
        r = _run_diffusion(STREAMING_MODEL.AB, COLLISION_MODEL.BGK, 2000)
        center = float(r["TF"][NX // 2, NY // 2])
        assert center < T_HOT, f"Center not cooled: {center:.4f} >= {T_HOT:.4f}"


class TestBGKEvenoddDiffusion:
    """BGK + EVENODD (AA) 纯扩散稳定性。"""

    def test_2000_steps_stable(self):
        r = _run_diffusion(STREAMING_MODEL.AA, COLLISION_MODEL.BGK, 2000)
        tf, ts = r["TF"], r["TS"]
        assert not np.any(np.isnan(tf)), "TF NaN"
        assert not np.any(np.isnan(ts)), "TS NaN"
        assert np.min(tf) >= 0.0, f"TF < 0: {np.min(tf):.4f}"
        assert np.max(tf) <= T_HOT * 1.01, f"TF max={np.max(tf):.4f}"
        assert np.min(ts) >= 0.0, f"TS < 0: {np.min(ts):.4f}"
        assert np.max(ts) <= T_HOT * 1.01, f"TS max={np.max(ts):.4f}"

    def test_gradient_decayed(self):
        r = _run_diffusion(STREAMING_MODEL.AA, COLLISION_MODEL.BGK, 2000)
        center = float(r["TF"][NX // 2, NY // 2])
        assert center < T_HOT


class TestMRTSplitDiffusion:
    """MRT + SPLIT 纯扩散。"""

    def test_2000_steps_stable(self):
        r = _run_diffusion(STREAMING_MODEL.AB, COLLISION_MODEL.MRT, 2000)
        tf, ts = r["TF"], r["TS"]
        assert not np.any(np.isnan(tf)), "TF NaN"
        assert not np.any(np.isnan(ts)), "TS NaN"
        assert np.min(tf) >= 0.0, f"TF < 0: {np.min(tf):.4f}"
        assert np.max(tf) <= T_HOT * 1.01, f"TF max={np.max(tf):.4f}"
        assert np.min(ts) >= 0.0, f"TS < 0: {np.min(ts):.4f}"
        assert np.max(ts) <= T_HOT * 1.01, f"TS max={np.max(ts):.4f}"

    def test_gradient_decayed(self):
        r = _run_diffusion(STREAMING_MODEL.AB, COLLISION_MODEL.MRT, 2000)
        center = float(r["TF"][NX // 2, NY // 2])
        assert center < T_HOT


class TestMRTEvenoddDiffusion:
    """MRT + EVENODD (AA) 纯扩散稳定性。

    旧注：AA 单缓冲 NEE 时序限制导致 ~10% 有界过冲（阈值曾放宽到
    T_HOT*1.20）。 修复奇数步 D2Q5 MRT 奇偶重排错误
    （g_comp[LR[q]][idx] 读法本就还原标准序，重排反而打乱 q1↔q2/q3↔q4）
    后，AA+MRT 过冲坍缩到与 AB 相同水平（≤1%），阈值随之收紧。
    """

    def test_2000_steps_stable(self):
        r = _run_diffusion(STREAMING_MODEL.AA, COLLISION_MODEL.MRT, 2000)
        tf, ts = r["TF"], r["TS"]
        assert not np.any(np.isnan(tf)), "TF NaN"
        assert not np.any(np.isnan(ts)), "TS NaN"
        assert np.min(tf) >= 0.0, f"TF < 0: {np.min(tf):.4f}"
        assert np.max(tf) <= T_HOT * 1.01, f"TF max={np.max(tf):.4f}"
        assert np.min(ts) >= 0.0, f"TS < 0: {np.min(ts):.4f}"
        assert np.max(ts) <= T_HOT * 1.01, f"TS max={np.max(ts):.4f}"


class TestDiffusionLongRun:
    """长时间纯扩散稳定性（只测最稳定的组合）。"""

    def test_bgk_split_10k(self):
        r = _run_diffusion(STREAMING_MODEL.AB, COLLISION_MODEL.BGK, 10000)
        tf = r["TF"]
        assert not np.any(np.isnan(tf)), "TF NaN after 10k steps"
        center = float(tf[NX // 2, NY // 2])
        mean_val = float(np.mean(tf))
        # 长时间扩散后中心应接近均值
        assert abs(center - mean_val) < 0.25 * T_HOT, (
            f"10k: center={center:.4f}, mean={mean_val:.4f}"
        )

    def test_bgk_evenodd_10k(self):
        r = _run_diffusion(STREAMING_MODEL.AA, COLLISION_MODEL.BGK, 10000)
        tf = r["TF"]
        assert not np.any(np.isnan(tf)), "TF NaN after 10k steps"
        assert np.min(tf) >= 0.0
        assert np.max(tf) <= T_HOT * 1.01
