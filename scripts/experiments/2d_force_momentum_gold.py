"""体积力动量守恒黄金判据（全权重强制；False 逃生舱已删除）。

**为什么这个判据是决定性的**：在**完全周期**域中施加**均匀**体积力 F，
无壁面、无剪切、无稳态过程，牛顿第二定律要求总动量线性增长

    d⟨ρu_x⟩/dt = F_x / ρ        （LU: dx = dt = 1 ⇒ ⟨u_x⟩(t) = g·t）

这里没有任何可辩解的余地：不涉及壁面 BC、不涉及稳态判据、也不涉及 Ma² 修正
（Ma² 项改变的是剖面，不是这一步的增量）。

全权重口径：BGK 恒移 u*=v+F/2、源权重 (1−ω/2)，净注入严格等于 g
（斜率/g = 1.00000，5 位有效数字）。旧的 `set_guo_velocity_shift(False)`
逃生舱（未偏移 + 梯形权重，斜率/g = 0.23077，注入缺失 77%）已退役：
任何取值都点名 raise「was removed」（R86/R57）。

运行：
    .venv/Scripts/python.exe scripts/experiments/2d_force_momentum_gold.py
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
from LBM.util.flag import BC_FLOW

NX, NY = 16, 16
NU = 0.05


def periodic_forced(gx, steps=4000, sample_every=200, fit_from=0):
    """四壁全周期 + 均匀体积力；返回 (步-均值速度采样, 一步注入量)。"""
    s = LBM2DSolver(X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name="gold")
    s.visco[None] = NU
    s.ext_f[None] = ti.Vector([gx, 0.0, 0.0])
    s.init_python()
    for b in (0, 1, 2, 3):
        s.set_BC(b, BC_FLOW.periodic)
    s.init_kernel()

    # 一步注入量：从静止起步，第 1 步的全场平均 u_x 就是纯源项矩
    s.step()
    one_step = float(s.v.to_numpy()[:, :, 0, 0].mean())

    samples = [(1, one_step)]
    for t in range(2, steps + 1):
        s.step()
        if t % sample_every == 0:
            samples.append((t, float(s.v.to_numpy()[:, :, 0, 0].mean())))
    samples = [p for p in samples if p[0] >= fit_from]
    return samples, one_step


def main():
    print("=" * 96)
    print("完全周期均匀体积力：d<u_x>/dt 必须等于 g（LU, rho≡1）——牛顿第二定律，无壁面无稳态")
    print(f"nu={NU}  全权重：u*=v+F/2 + 源权重 (1-w/2) ⇒ 净注入 = g")
    print("=" * 96)
    print("g 扫描（增量越大，f32 量化伪影越小；用于分离伪影与真实系统偏差）")
    print(f"{'g':>11}{'步数':>7}{'口径':>9}{'斜率/g':>12}{'解析预测':>12}{'偏差':>11}")

    scan = [(1.0e-6, 4000, 200, 200), (1.0e-5, 1000, 50, 100), (1.0e-4, 300, 20, 20)]
    for gx, steps, every, fit_from in scan:
        samples, one_step = periodic_forced(
            gx, steps=steps, sample_every=every, fit_from=fit_from
        )
        t = np.array([a for a, _ in samples], dtype=np.float64)
        u = np.array([b for _, b in samples], dtype=np.float64)
        slope = float(np.polyfit(t, u, 1)[0]) / gx
        print(f"{gx:>11.1e}{steps:>7}{'full':>9}"
              f"{slope:>12.5f}{1.0:>12.5f}{slope - 1.0:>+11.2e}", flush=True)
        print("-" * 96, flush=True)

    print()
    print("判据：全权重（唯一档）的斜率/g → 1.0000（f32 伪影随 g 增大而消失）。")
    legacy_off_rejected()
    print("=" * 96)


def legacy_off_rejected():
    """自证旧 False 档点名 raise（R86）；True 是 no-op，读数不依赖调用它。"""
    s = LBM2DSolver(X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name="gold_legacy")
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
