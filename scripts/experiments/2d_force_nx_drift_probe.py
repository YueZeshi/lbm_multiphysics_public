"""Poiseuille 幅值 NX 依赖 + 慢下漂探针（，guo_shift 新默认下复查）。

开放项（`` §3）：
在旧默认（全权重）下，Poiseuille 幅值比对周期长度 NX 单调（0.966→0.990），
且过峰后以 ≈1.1e-7/步 线性下漂（f32≈f64，非舍入伪影）。根因未定位。

本脚本在新默认（`guo_shift=True` 教科书完整 Guo）下复查：
  A. NX 扫描（H=24, ν=0.05, g=3e-5, 16000 步）——NX 依赖是否仍在；
  B. 长时间轨迹 + 诊断（NX=4, 140k 步，每 2000 步采样）：
     u_max、⟨ρ⟩、max|ρ−1|、u_x 的 x-均匀性（max|x-偏差|/u_max）。

判读线索：
  - 若幅值比的 NX 依赖消失、下漂消失 → 开放项随旧方案一并消亡，可结题；
  - 若仍在 → x-均匀性指标直接暴露波长 NX 的慢模（NEE 缝合/周期回卷），
    ⟨ρ⟩ 漂移暴露质量泄漏（ρ→ν_eff 耦合）。

运行：
    .venv/Scripts/python.exe scripts/experiments/2d_force_nx_drift_probe.py sweep
    .venv/Scripts/python.exe scripts/experiments/2d_force_nx_drift_probe.py trace
    .venv/Scripts/python.exe scripts/experiments/2d_force_nx_drift_probe.py        # 全部
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import taichi as ti

FP = int(os.environ.get("PROBE_FP", "32"))
ti.init(arch=ti.cpu, default_fp=ti.f64 if FP == 64 else ti.f32)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

NU, GX = 0.05, 3.0e-5
U_TH = GX * 24 * 24 / (8.0 * NU)  # H=24 教科书幅值


def build(nx, ny=25):
    s = LBM2DSolver(X=nx, Y=ny, Z=1.0, dx=1.0, dt=1.0, name="nxprobe")
    s.visco[None] = NU
    s.ext_f[None] = ti.Vector([GX, 0.0, 0.0])
    s.init_python()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.init_kernel()
    return s


def diagnostics(s):
    """(u_max, mean_rho, max|rho-1|, x-非均匀度, y-剖面 x 均值)。"""
    v = s.v.to_numpy()[:, :, 0, 0]  # (nx, ny) u_x
    rho = s.rho.to_numpy()
    ui = v[1:-1, 1:-1]              # 内部区（去壁面两层）
    u_max = float(np.abs(ui).max())
    x_dev = float(np.abs(ui - ui.mean(axis=0, keepdims=True)).max()) if ui.shape[0] > 1 else 0.0
    prof = ui.mean(axis=0)
    return u_max, float(rho.mean()), float(np.abs(rho - 1.0).max()), x_dev, prof


def scan_nx():
    print("\n" + "=" * 96)
    print(f"A. NX 扫描：H=24, nu={NU}, g={GX}, guo_shift 默认, 16000 步")
    print("   （旧默认参考：0.9656/0.9740/0.9789/0.9838/0.9861/0.9897 @NX=4/6/8/12/16/32）")
    print("=" * 96)
    print(f"{'NX':>6}{'幅值比':>12}{'deficit':>12}{'x-非均匀度/u_max':>20}")
    for nx in (4, 6, 8, 12, 16, 32):
        s = build(nx)
        for _ in range(16000):
            s.step()
        u_max, _, _, x_dev, _ = diagnostics(s)
        print(f"{nx:>6}{u_max / U_TH:>12.5f}{1 - u_max / U_TH:>+12.5f}"
              f"{x_dev / u_max:>20.3e}", flush=True)


def trace_time():
    print("\n" + "=" * 96)
    print(f"B. 时间轨迹：NX=4, H=24, nu={NU}, g={GX}, guo_shift 默认, 140k 步"
          + ("  [f64]" if FP == 64 else "  [f32]"))
    print("   （旧默认参考：峰 0.9662 @10-12k 步，随后 ≈1.1e-7/步 线性下漂）")
    print("=" * 96)
    print(f"{'步数':>9}{'u_max':>13}{'幅值比':>11}{'⟨ρ⟩-1':>12}"
          f"{'max|ρ-1|':>11}{'x-非均匀度/u_max':>19}")
    s = build(4)
    rows = []
    for t in range(1, 140001):
        s.step()
        if t % 2000 == 0:
            u_max, mr, er, x_dev, _ = diagnostics(s)
            rows.append((t, u_max, mr, er, x_dev))
            print(f"{t:>9}{u_max:>13.6e}{u_max / U_TH:>11.5f}{mr - 1:>+12.3e}"
                  f"{er:>11.3e}{x_dev / u_max if u_max else 0.0:>19.3e}", flush=True)
    # 下漂速率：峰后线性拟合
    arr = np.array(rows)
    pk = int(np.argmax(arr[:, 1] / U_TH))
    if pk < len(arr) - 2:
        tail = arr[pk:]
        rate = np.polyfit(tail[:, 0], tail[:, 1] / U_TH, 1)[0]
        print(f"\n峰值幅值比 = {arr[pk, 1] / U_TH:.5f} @ {int(arr[pk, 0])} 步；"
              f"峰后下漂速率 = {rate:.3e}/步")
    return rows


MODES = {"sweep": scan_nx, "trace": trace_time}


def main():
    mode = (sys.argv[1] if len(sys.argv) > 1 else "all").lower()
    print("=" * 96)
    print(f"Poiseuille NX/漂移探针（LU, dx=dt=1, default_fp=f{FP}, on-grid 壁面, "
          f"guo_shift 默认）")
    print("=" * 96)
    for name, fn in MODES.items():
        if mode in ("all", name):
            fn()
    print("\nDONE")


if __name__ == "__main__":
    main()
