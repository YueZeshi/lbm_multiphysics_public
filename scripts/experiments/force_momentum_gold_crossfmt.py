"""体积力动量守恒黄金判据 —— 跨格式诊断（全权重强制）。

把 2D 的判据（见 `2d_force_momentum_gold.py`）同样施加到 **3D**，回答一个
必须回答的问题：

     2D 与 3D 在「完全周期 + 均匀体积力」下是否都满足 d⟨u⟩/dt = g？

口径：2D/3D BGK 恒移 u*=v+F/2、源权重 (1−ω/2)；3D MRT 走矩空间逐模
(1−s_i/2)（守恒模 margin=1）。旧的 `set_guo_velocity_shift(False)` 逃生舱
（未偏移梯形权重，斜率/g = 0.23077）已删除，False 点名 raise「was removed」
（R86/R57）；不再有 A/B 两档。

本脚本只做**诊断**，不改任何求解器代码。

运行：
    .venv/Scripts/python.exe scripts/experiments/force_momentum_gold_crossfmt.py
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NU = 0.05
GX = 1.0e-4          # 增量须远大于 f32 量化底
STEPS = 300
SAMPLE_EVERY = 20
FIT_FROM = 20


def _slope_over_g(samples):
    t = np.array([a for a, _ in samples], dtype=np.float64)
    u = np.array([b for _, b in samples], dtype=np.float64)
    return float(np.polyfit(t, u, 1)[0]) / GX


def run_2d():
    n = 16
    # LBM2DSolver 无 collision_model 形参；默认即 BGK + AB（_core.py 构造）。
    s = LBM2DSolver(X=n, Y=n, Z=1.0, dx=1.0, dt=1.0, name="gold2d")
    s.set_BC(0, BC_FLOW.periodic); s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.periodic); s.set_BC(3, BC_FLOW.periodic)
    s.set_viscosity(NU)
    s.ext_f[None] = ti.Vector([GX, 0.0, 0.0])
    s.init_simulation()
    samples = []
    for t in range(1, STEPS + 1):
        s.step()
        if t % SAMPLE_EVERY == 0:
            samples.append((t, float(s.v.to_numpy()[..., 0].mean())))
    return _slope_over_g([p for p in samples if p[0] >= FIT_FROM])


def run_3d(collision=COLLISION_MODEL.BGK):
    n = 8
    s = LBM3DSolver(float(n), float(n), float(n), 1.0, 1.0, "gold3d",
                    isThermal=False, isChemical=False, isPoro=False,
                    isRadiation=False, streaming_model=STREAMING_MODEL.AB,
                    collision_model=collision)
    for f in range(6):
        s.set_BC(f, BC_FLOW.periodic)
    s.set_viscosity(NU)
    s.ext_f[None] = ti.Vector([GX, 0.0, 0.0])
    s.init_simulation()
    samples = []
    for t in range(1, STEPS + 1):
        s.step()
        if t % SAMPLE_EVERY == 0:
            samples.append((t, float(s.v.to_numpy()[..., 0].mean())))
    return _slope_over_g([p for p in samples if p[0] >= FIT_FROM])


def main():
    print("=" * 92)
    print("体积力动量守恒黄金判据 —— 跨格式（完全周期 + 均匀体积力，d<u_x>/dt 必须 = g）")
    print(f"nu={NU}  g={GX:.1e}  steps={STEPS}  全权重强制")
    print("=" * 92)
    print(f"{'格式':<26}{'斜率/g':>12}{'解析预测':>12}{'偏差':>12}{'判定':>12}")

    for label, slope in (("2D BGK (全权重)", run_2d()),
                         ("3D BGK (全权重)", run_3d()),
                         ("3D MRT (矩空间逐模)", run_3d(COLLISION_MODEL.MRT))):
        print(f"{label:<26}{slope:>12.5f}{1.0:>12.5f}{slope - 1.0:>+12.2e}"
              f"{'OK' if abs(slope - 1) < 0.01 else '需复核':>12}", flush=True)

    print()
    print("读法：三档都须落在 1.0 上；旧的未偏移梯形档已删除（False 点名 raise）。")
    legacy_off_rejected()
    print("=" * 92)


def legacy_off_rejected():
    """自证旧 False 档点名 raise（R86）；True 是 no-op。"""
    s = LBM2DSolver(X=8, Y=8, Z=1.0, dx=1.0, dt=1.0, name="gold_crossfmt_legacy")
    try:
        s.set_guo_velocity_shift(False)
    except ValueError as exc:
        assert "set_guo_velocity_shift(False) was removed" in str(exc), exc
        print(f"False 逃生舱: ValueError({exc})", flush=True)
    else:
        raise AssertionError("set_guo_velocity_shift(False) did not raise")
    s.set_guo_velocity_shift(True)
    assert s.guo_shift is True


if __name__ == "__main__":
    main()
