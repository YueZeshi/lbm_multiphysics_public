"""MRT 均匀静止场 ρ→1e-8：是 MRT 特有吗？随 dx/ν 怎么走？BGK 同夹具做对照。

签名（本轮实测）：X=Y=Z=0.1, dx=dt=0.1（ν_lu 0.001…2 全档）+ set_viscosity +
init_python ⇒ MRT 第 1 步后 sum(rho)=1e-08（每格 1e-8，|v|=0）。

运行：`PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/mrt3d_static_init_collapse_control.py`
（报告 §28.9.A 的对照腿；原为 `_tmp/probe_mrt_uniform_collapse_control.py`， 迁入）。
"""
import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TI_CPU_MULTI_THREAD"] = "0"
import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.float64)
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import COLLISION_MODEL


def probe(tag, size, dx, dt, nu, collision):
    s = LBM3DSolver(size, size, size, dx, dt, f"mrtctl_{tag}", isThermal=False,
                    isChemical=False, collision_model=collision)
    s.set_viscosity(nu)
    s.init_python()
    rho0 = float(s.rho.to_numpy().sum())
    v0 = float(np.abs(s.v.to_numpy()).max())
    sums = []
    for _ in range(3):
        s.step()
        sums.append(float(s.rho.to_numpy().sum()))
    print(f"{tag:34s} dx={dx:<6g} dt={dt:<6g} nu={nu:<8g} "
          f"{collision.name:3s} sum(rho)0={rho0:.6e} |v|0={v0:.1e} "
          f"-> {[f'{x:.4e}' for x in sums]}")


BGK = COLLISION_MODEL.BGK
MRT = COLLISION_MODEL.MRT
probe("phys_box_MRT", 0.1, 0.1, 0.1, 0.05, MRT)
probe("phys_box_BGK", 0.1, 0.1, 0.1, 0.05, BGK)
probe("lu_box_MRT", 1.0, 1.0, 1.0, 0.05, MRT)
probe("lu_box_BGK", 1.0, 1.0, 1.0, 0.05, BGK)
probe("mrt_full_shape_MRT", 0.1, 0.01, 0.001, 1e-5, MRT)
