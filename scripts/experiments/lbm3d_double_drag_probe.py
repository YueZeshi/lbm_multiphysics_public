"""3D 双重 Darcy 拖曳判决台 —— 2D 的「单通道」裁定有没有移植到 3D？

背景（公式级审计，报告
 §F-1）：
LBM2D 在 判定多孔阻力只能活在**碰撞的 Guo 力单通道**
（`LBM2D/_flow.py:538-551` 记载：宏观速度整除是第二重拖曳，NEE 下被
`sync_macro_from_f` 掩盖、NEBB/ES/REG/BOUZIDI 下存活，AB/NEBB 实测 −45 %）。
读码发现 LBM3D 的 `_ab_macro_flow_sparse`（`LBM3D/_evolution.py:1713-1732`）
**仍有**该整除，而 `darcy_force`（`:2197-2232`）同时打出同一笔阻力；
`sync_macro_from_f` 只在 NEE(:1134-1136) 与 REGULARIZED(:1139-1141) 被调用。
⇒ 预测按边界模型分档。

跑前预登记的预测（跑后只追加读数，不改口）：
  设 β = ε·ν_lu·K。碰撞通道每步精确注入 −β·v，故单通道稳态 u = F/β。
  若宏观整除 v ← v/(1+β/2) 存活并被下一步的力读到（反馈进状态），定态满足
      v = (v + F − β·v)/(1+β/2)  ⇒  v·[(1+β/2)−(1−β)] = F  ⇒  u = F/(1.5·β)
  ⇒ 双重计数把阻力放大 **1.5 倍**（幅值 **−33.3 %**），与 β 大小无关（一阶）。
  NEE / REGULARIZED 腿：sync 用未整除的 v 覆写 → u ≈ F/β（与既有门
      `tests/flow/test_lbm3d_vv_ladder.py::TestPorousDarcyAmplitude3D` 的 rel<5 % 一致，
      该门全周期面 + 缺省 NEE ⇒ 对本缺陷结构性失明）。
  NEBB / BOUZIDI / ES 腿：整除存活 → u ≈ F/(1.5β)，即 NEE 读数的 **0.667 倍**。
  AA 腿不参与判决：`_evolution.py:441` 明确 `v_collide = v`（碰撞吃未整除值），
      整除只影响落盘读数。

判据 = 两档读数之比 vs 0.667；不是「有没有 NaN」。

用法（串行 CPU；**给多个模式名时自动一腿一子进程**，单进程内连开多个 3D 求解器
会撞 `MemoryError: bad allocation` = 本仓记载的环境级，不是判据失败）：
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \\
      .venv/Scripts/python.exe scripts/experiments/lbm3d_double_drag_probe.py
    ... lbm3d_double_drag_probe.py NEBB          # 单腿
    ... lbm3d_double_drag_probe.py NEBB ES       # 多腿 ⇒ 内部各自起进程
内存紧张时加 `TI_ADV_OPT=0`（advanced_optimization=False，降低大融合核的 LLVM 编译峰值）。
"""

from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

ti.init(arch=ti.cpu, default_fp=ti.f32, cpu_max_num_threads=1)

from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NX, NY, NZ = 12, 8, 8
EPS, K, FC = 0.5, 2.0, 5.0
NU_LU = 0.1
FX = 1e-4
STEPS = 3000

BETA = EPS * NU_LU * K            # = 0.1
U_SINGLE = FX / BETA              # 碰撞单通道稳态
U_DOUBLE = FX / (1.5 * BETA)      # 叠加宏观整除的定态


def ti_vec_x(fx: float):
    return ti.Vector([fx, 0.0, 0.0])


def run(model: BC_MODEL, streaming=STREAMING_MODEL.AB) -> float:
    s = LBM3DSolver(float(NX), float(NY), float(NZ), 1.0, 1.0, "drag_probe",
                    isThermal=False, isChemical=False, isPoro=True,
                    streaming_model=streaming,
                    collision_model=COLLISION_MODEL.BGK)
    # ti.static 分支 ⇒ 编译期常量，必须在任何步进/初始化写入前定案
    s.boundary_condition_model = model
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_viscosity(NU_LU)
    mask = np.ones((NX, NY, NZ), dtype=np.float32)
    s.set_poro_Darcy(mask, K)
    s.ext_f[None] = ti_vec_x(FX)
    s.init_simulation()
    s.solid.fill(EPS)
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()
    if not np.all(np.isfinite(v)):
        return float("nan")
    return float(v[..., 0].mean())


def _spawn_legs(names: list[str]) -> int:
    """每腿一个子进程。

    同进程连开多个 3D 求解器会撞本仓记载的环境雷（`MemoryError: bad allocation`，
    AGENTS「每腿一个子进程：同进程建 18 个求解器会涨到 ~350 MB 且崩溃即丢缓冲输出」）。
    捕获子进程输出必须显式 `encoding="utf-8"`（Windows 上 `text=True` 缺省按 gbk 解码）。
    """
    import subprocess

    readings = {}
    rc = 0
    for name in names:
        proc = subprocess.run([sys.executable, str(Path(__file__)), "--leg", name],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        lines = [ln for ln in (proc.stdout or "").splitlines() if "u_mean=" in ln]
        if lines:
            print(lines[-1], flush=True)
            readings[name] = float(lines[-1].split("u_mean=")[1].split()[0])
        else:
            tail = " / ".join((proc.stderr or "").strip().splitlines()[-3:])
            print(f"{name:12s} EXIT={proc.returncode} {tail[:300]}", flush=True)
            rc = 1
    for a, b in [("NEBB", "NEE"), ("BOUZIDI", "NEE"), ("ES", "NEE")]:
        if a in readings and b in readings:
            print(f"ratio {a}/{b} = {readings[a] / readings[b]:.4f}  (predicted 0.6667)",
                  flush=True)
    return rc


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--leg":
        u = run(getattr(BC_MODEL, argv[1]))
        print(f"{argv[1]:12s} u_mean={u:.6e}  u/u_single={u / U_SINGLE:6.4f}  "
              f"u/u_double={u / U_DOUBLE:6.4f}", flush=True)
        return 0
    names = argv or ["NEE", "REGULARIZED", "NEBB", "BOUZIDI", "ES"]
    print(f"beta={BETA}  u(single-channel F/beta)={U_SINGLE:.6e}  "
          f"u(double  F/1.5beta)={U_DOUBLE:.6e}  predicted ratio={U_DOUBLE/U_SINGLE:.4f}",
          flush=True)
    if len(names) > 1:
        return _spawn_legs(names)
    u = run(getattr(BC_MODEL, names[0]))
    print(f"{names[0]:12s} u_mean={u:.6e}  u/u_single={u / U_SINGLE:6.4f}  "
          f"u/u_double={u / U_DOUBLE:6.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
