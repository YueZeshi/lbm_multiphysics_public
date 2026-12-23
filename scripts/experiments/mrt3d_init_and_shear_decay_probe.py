"""test_mrt_full 更正腿的实测标定探针（报告 §28.9 第一条）。

背景：本模块旧夹具只调 `static_init_kernel()`（仅写 e19/w19/e7/w7 格子常数），
从不调 `init_simulation()`/`init_kernel()` 播种分布 → f≡0 → 一步后 ρ 塌到
1e-8 地板，而断言口径是 `isfinite` / `rho.min() > 0` → 死场上恒绿。

本探针测：①正确初始化路径下各格式/碰撞的「活场」读数；②M19/invM19 互逆自洽；
③周期剪切衰减：Σρu_x 守恒 + u_max 对解析 exp(−ν k² t) 的幅值比（BGK vs MRT）。

运行：`PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/mrt3d_init_and_shear_decay_probe.py`
（f32 腿加 `FP32=1`；原为 `_tmp/probe_mrt_full_fix.py`， 迁入）。
"""
import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TI_CPU_MULTI_THREAD"] = "0"
import numpy as np
import taichi as ti

FP = ti.float32 if os.environ.get("FP32") else ti.float64
ti.init(arch=ti.cpu, default_fp=FP)
print("default_fp =", "float32" if FP is ti.float32 else "float64")
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

N = 16
DX = 1.0
DT = 1.0


def make(model, streaming, name, nu=None):
    s = LBM3DSolver(N * DX, N * DX, N * DX, DX, DT, name,
                    isThermal=False, isChemical=False,
                    streaming_model=streaming, collision_model=model)
    if nu is not None:
        s.set_viscosity(nu)
    s.init_simulation()
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    return s


print("=== ① 活场读数（init_simulation 播种，静止均匀场 16^3 格，10 步） ===")
for st in (STREAMING_MODEL.AB, STREAMING_MODEL.AA):
    for cm in (COLLISION_MODEL.BGK, COLLISION_MODEL.MRT):
        s = make(cm, st, f"alive_{st.name}_{cm.name}")
        rho0 = s.rho.to_numpy()
        sum0 = float(rho0.sum())
        cells = rho0.size
        for _ in range(10):
            s.step()
        rho = s.rho.to_numpy()
        v = s.v.to_numpy()
        m19 = float(np.abs(s.M19.to_numpy()).sum())
        print(f"  {st.name:>2}/{cm.name:<3} mean(rho)0={sum0/cells:.9f} "
              f"rel_sum_drift(10)={(rho.sum()-sum0)/sum0:+.3e} "
              f"ptp={np.ptp(rho):.3e} |v|max={np.abs(v).max():.3e} |M19|={m19:.4e}")

print("=== ② M19/invM19 互逆自洽（numpy，播种后） ===")
s = make(COLLISION_MODEL.MRT, STREAMING_MODEL.AB, "m19_roundtrip")
M = s.M19.to_numpy()
Mi = s.invM19.to_numpy()
print(f"  max|invM19 @ M19 - I| = {np.abs(Mi @ M - np.eye(19)).max():.3e}   "
      f"|M19| abs-sum = {np.abs(M).sum():.4e}")

print("=== ③ 周期剪切衰减 u_x = A sin(2 pi y / L)，nu_lu=0.02 ===")
for cm in (COLLISION_MODEL.BGK, COLLISION_MODEL.MRT):
    nu = 0.02
    s = make(cm, STREAMING_MODEL.AB, f"shear_{cm.name}", nu=nu)
    k = 2.0 * np.pi / N
    A = 1e-3
    ux_seed = np.broadcast_to((A * np.sin(k * np.arange(N)))[None, :, None], (N, N, N))
    s.v.from_numpy(np.stack([ux_seed, np.zeros_like(ux_seed), np.zeros_like(ux_seed)],
                            axis=-1))
    s.rho.fill(1.0)
    s.init_kernel()
    rho = s.rho.to_numpy()
    px0 = float((rho * s.v.to_numpy()[..., 0]).sum())
    print(f"  {cm.name}: nu_lu={float(s.visco[None]):.4f} tau={3*nu+0.5:.4f} "
          f"decay=exp(-{nu*k*k:.3e} n)  px0={px0:.3e}")
    checks = {1, 20, 100, 200, 400}
    for n in range(1, 401):
        s.step()
        if n not in checks:
            continue
        rho = s.rho.to_numpy()
        ux = s.v.to_numpy()[..., 0]
        exact = A * np.exp(-nu * k * k * n)
        print(f"    n={n:4d} ux_max={ux.max():.9f} exact={exact:.9f} "
              f"ratio={ux.max()/exact:.6f} px={float((rho*ux).sum()):+.3e} "
              f"rel_sum_rho={(float(rho.sum())-N**3)/N**3:+.2e}")
