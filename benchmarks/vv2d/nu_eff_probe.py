"""格式等效黏度探针：Taylor–Green 衰减率 vs 解析 −4νk²（benchmarks/vv2d）。

正确播种（2026-09-17 教训）：
  - AB/AA/ET：init_python() → 写 v → init_kernel()（分布与宏一致播种；
    init_simulation 会按默认 IC 把 v 清零，后置播种对 AA 是脏初始态）
  - SLBM：init_simulation() 后写 v + u_slbm（速度级，无分布可播种）

当前读数（64², 1500 步, 晚窗拟合 t≥150；2026-09-17 SLBM 迎风松弛修复后，
w=5.98ν 通道对齐标定）：
  tau=1.25: AB 1.0020x  AA 1.0020x  SLBM ≈1.01x（TG +6% 为方案几何依赖）
  tau=2.00: AB 0.9344x  AA 0.9350x
（AB/AA 精确对齐；SLBM BGK 修复前为 0.41×/0.19×，详见
  tests/docs/experiments/slbm_bgk_realignment_2026-09.md §5。）
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

NX = 64
U0 = 0.05


def tg_rate(sm, nu, steps=1500, fit_from=150):
    import taichi as ti

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(
        X=NX, Y=NX, Z=1.0, dx=1.0, dt=1.0, name=f"tgprobe_{sm.name}_{nu}",
        isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=sm, collision_model=COLLISION_MODEL.BGK,
    )
    s._allocate_fields()
    from LBM.util.flag import BC_FLOW

    for b in range(4):
        s.set_BC(b, BC_FLOW.periodic)
    s.visco[None] = nu
    x = (np.arange(NX) + 0.5) / NX * 2.0 * np.pi
    X, Y = np.meshgrid(x, x, indexing="ij")
    arr = np.stack([U0 * np.cos(X) * np.sin(Y), -U0 * np.sin(X) * np.cos(Y),
                    np.zeros_like(X)], axis=-1).astype(np.float32)[..., None, :]
    if sm == STREAMING_MODEL.SLBM:
        s.slbm.init_slbm()
        s.init_simulation()
        s.v.from_numpy(arr)
        s.u_slbm.from_numpy(arr)
    else:
        s.init_python()
        s.v.from_numpy(arr)
        s.init_kernel()
    ts, es = [], []
    for t in range(1, steps + 1):
        s.step()
        if t % 5 == 0 and t >= fit_from:
            ts.append(t)
            es.append(0.5 * float((s.v.to_numpy()[..., :2] ** 2).sum()))
    k = 2.0 * np.pi / NX
    fit = np.polyfit(ts, np.log(np.maximum(es, 1e-30)), 1)[0]
    return fit, -4.0 * nu * k * k


def main():
    from LBM.util.flag import STREAMING_MODEL

    for tau in (1.25, 2.0):
        nu = (tau - 0.5) / 3.0
        r_th = -4.0 * nu * (2.0 * np.pi / NX) ** 2
        row = [f"tau={tau}:"]
        for sm in (STREAMING_MODEL.AB, STREAMING_MODEL.AA, STREAMING_MODEL.SLBM):
            r, _ = tg_rate(sm, nu)
            row.append(f"{sm.name}={r / r_th:.4f}x")
        print("  ".join(row))


if __name__ == "__main__":
    main()
