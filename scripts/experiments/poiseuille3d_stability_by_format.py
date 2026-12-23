"""3D 壁算例稳定域判决：ν_lu=0.0375（旧工作点）× {AB,AA} × {BGK,MRT}。

报告 §28.6 用：此前「AB-BGK 在该工作点第 675 步 NaN」的读数来自**未钉
streaming_model** 的探针（构造默认 = AA），所以它是 AA 的读数。本探针把两格式
分开测，判「工作点掉出稳定域」这一归因在 AB 上是否成立（若不成立 ⇒ 旧夹具的
不稳定属 AA + Route B 幅值放大，工作点迁移的理由要改写）。

每 25 步查一次有限性并早退（NaN 步号分辨率 25 步；判定「稳定到 3000」= 全程有限）。
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NX, NY, NZ = 20, 16, 12
H = NY - 1
DX, DT = 2e-4, 5e-5
FX_LU = 1e-4
STEPS = 3000


def onset(streaming, col, nu_lu):
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM3DSolver(NX * DX, NY * DX, NZ * DX, DX, DT,
                    f"onset_{streaming.name}_{col.name}",
                    isThermal=False, isChemical=False,
                    collision_model=col, streaming_model=streaming)
    for face, bc in ((0, BC_FLOW.periodic), (1, BC_FLOW.periodic),
                     (2, BC_FLOW.wall), (3, BC_FLOW.wall),
                     (4, BC_FLOW.periodic), (5, BC_FLOW.periodic)):
        s.set_BC(face, bc)
    s.set_viscosity(nu_lu * DX * DX / DT)
    s.ext_f[None] = ti.Vector([FX_LU, 0.0, 0.0])
    s.init_simulation()
    u_ana = FX_LU * H**2 / (8.0 * nu_lu)
    for step in range(1, STEPS + 1):
        s.step()
        if step % 25 == 0 or step == 1:
            v = s.v.to_numpy()
            if not np.all(np.isfinite(v)):
                print(f"{streaming.name}/{col.name} nu_lu={nu_lu}: "
                      f"NaN by step {step}")
                return None
    prof = v[..., 0].mean(axis=(0, 2)).astype(np.float64)
    umax = float(np.max(np.abs(prof)))
    coef = np.polyfit(np.arange(len(prof), dtype=np.float64), prof, 2)
    nu_eff = -FX_LU / (2.0 * coef[0])
    print(f"{streaming.name}/{col.name} nu_lu={nu_lu}: 稳定到 {STEPS} 步  "
          f"u_max={umax:.8f} err={umax / u_ana - 1:+.3%} ν_eff/ν={nu_eff / nu_lu:.4f} "
          f"Ma={umax:.4f}")
    return umax


if __name__ == "__main__":
    for nu in (0.0375, 0.1):
        for st in (STREAMING_MODEL.AB, STREAMING_MODEL.AA):
            for co in (COLLISION_MODEL.BGK, COLLISION_MODEL.MRT):
                onset(st, co, nu)
