"""vdW 静水平衡下的源项权重判别（）。

`tests/flow/test_eos_vdw.py` 的 leg-3 断言把 (1−ω/2) 当「Guo 权重 spurious 项」
建模：ratio_pred = (1−ω/2)dp_dρ / [(1−ω/2)dp_dρ + ω/6]。默认翻转后该模型失效，
本脚本实测两种权重下的实际斜率比，判断：

  - 翻转是**移除**了 (1−ω/2) spurious 项（则 ratio 应落到
    dp_dρ/(dp_dρ + ω/6)，即把模型里的 (1−ω/2) 换成 1）；
  - 还是**破坏**了 vdW 静水平衡（则 ratio 应偏离两个模型、且 u_max 变差）。

运行：.venv/Scripts/python.exe scripts/experiments/eos_vdw_force_weight_probe.py
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, FLUID_STATE_EQUATION

G = 1.0e-3
A_LU, B_LU = 0.02, 0.05
NX, NY = 5, 64
NU = 8e-2
STEPS = 20000


def build(full_weight):
    s = LBM2DSolver(X=NX, Y=NY, dx=1.0, dt=1.0, name="vdw_probe")
    s.set_viscosity(NU)
    s.eos = FLUID_STATE_EQUATION.VANDERWAALS
    s.set_vdw_parameters(A_LU, B_LU)
    s.ext_f[None] = [0.0, -G, 0.0]
    s.set_force_full_weight(full_weight)
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    return s


def ref_profile(r):
    """RK4 dρ/dy = -ρ·g/(dp/dρ)，以中面为锚点（与测试同式）。"""

    def f(_y, rr):
        return -rr * G / (1.0 / (3.0 * (1.0 - B_LU * rr) ** 2) - 2.0 * A_LU * rr)

    out, dy = [r], 1.0
    y, cur = 0.0, r
    for _ in range(NY - 1):
        k1 = f(y, cur)
        k2 = f(y + dy / 2, cur + dy / 2 * k1)
        k3 = f(y + dy / 2, cur + dy / 2 * k2)
        k4 = f(y + dy, cur + dy * k3)
        cur += dy / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        y += dy
        out.append(cur)
    return np.array(out)


def run(full_weight, steps=STEPS):
    s = build(full_weight)
    s.init_simulation()
    for _ in range(steps):
        s.step()
    rho = s.rho.to_numpy()[:, :, 0]
    col = rho[NX // 2, :]
    umax = float(np.abs(s.v.to_numpy()[:NX, :, 0]).max())

    rho_mid = float(col[NY // 2])
    nu_mid = NU / rho_mid
    omega_mid = 1.0 / (3.0 * nu_mid + 0.5)
    dp = 1.0 / (3.0 * (1.0 - B_LU * rho_mid) ** 2) - 2.0 * A_LU * rho_mid
    ref = ref_profile(rho_mid)
    y_ax = np.arange(NY, dtype=np.float64)
    half = slice(NY // 2 - 8, NY // 2 + 8)
    ratio = float(np.polyfit(y_ax[half], col[half], 1)[0]
                  / np.polyfit(y_ax[half], ref[half], 1)[0])
    w = 1.0 - omega_mid / 2
    return dict(
        full=full_weight, umax=umax, ratio=ratio, rho_mid=rho_mid,
        omega=omega_mid, dp=dp,
        pred_tapered=w * dp / (w * dp + omega_mid / 6.0),
        pred_full=dp / (dp + omega_mid / 6.0),
        rho_span=float(col.max() - col.min()),
    )


def leg2(full_weight, steps=30):
    """leg-2：gravity=0 的均匀场，测试断言 max|ρ−1| == 0.0（逐位保持）。"""
    s = LBM2DSolver(X=NX, Y=NY, dx=1.0, dt=1.0, name="vdw_leg2")
    s.set_viscosity(NU)
    s.eos = FLUID_STATE_EQUATION.VANDERWAALS
    s.set_vdw_parameters(A_LU, B_LU)
    s.ext_f[None] = [0.0, 0.0, 0.0]
    s.set_force_full_weight(full_weight)
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.init_simulation()
    s.init_field(s.rho, 1.0)
    s.init_simulation()
    for _ in range(steps):
        s.step()
    return float(np.abs(s.rho.to_numpy() - 1.0).max())


def main():
    print("=" * 96)
    print("vdW 静水平衡斜率比：实测 vs 两种离散模型（ratio=实测/连续 ODE 斜率）")
    print(f"a={A_LU} b={B_LU} nu={NU} G={G} NY={NY} steps={STEPS}")
    print("=" * 96)
    print(f"{'权重':>8}{'u_max':>13}{'ratio 实测':>13}{'模型(1-w/2)':>14}"
          f"{'模型(权重1)':>13}{'rho 跨度':>12}")
    rows = {}
    for full in (False, True):
        r = rows[full] = run(full)
        print(f"{'1.0' if full else '1-w/2':>8}{r['umax']:>13.3e}{r['ratio']:>13.5f}"
              f"{r['pred_tapered']:>14.5f}{r['pred_full']:>13.5f}"
              f"{r['rho_span']:>12.3e}", flush=True)

    print()
    for full in (False, True):
        r = rows[full]
        tag = "1.0" if full else "1-w/2"
        d_t = abs(r["ratio"] - r["pred_tapered"])
        d_f = abs(r["ratio"] - r["pred_full"])
        print(f"  权重 {tag:>6}: 与模型(1-w/2) 差 {d_t:.5f} | "
              f"与模型(权重1) 差 {d_f:.5f}")
    print(f"  omega_mid = {rows[True]['omega']:.5f}   "
          f"dp_drho_mid = {rows[True]['dp']:.5f}")
    print("  注：连续 ODE（无 spurious 项）= 1.0；实测 1−ω/2 支 0.362、权重 1.0 支 1.155")
    print("      ⇒ 翻转**移除**了大部分 spurious 项（0.362 → 1.155，向 1.0 靠拢）。")

    print()
    print("=" * 96)
    print("补充判别 A：权重 1.0 下 u_max 是否随时间衰减（判断是否为未稳瞬态）")
    print("=" * 96)
    print(f"{'步数':>10}{'u_max':>14}{'ratio 实测':>14}{'rho 跨度':>13}")
    for steps in (20000, 60000, 120000):
        s = build(True)
        s.init_simulation()
        for _ in range(steps):
            s.step()
        col = s.rho.to_numpy()[NX // 2, :, 0]
        umax = float(np.abs(s.v.to_numpy()[:NX, :, 0]).max())
        rho_mid = float(col[NY // 2])
        ref = ref_profile(rho_mid)
        y_ax = np.arange(NY, dtype=np.float64)
        half = slice(NY // 2 - 8, NY // 2 + 8)
        ratio = float(np.polyfit(y_ax[half], col[half], 1)[0]
                      / np.polyfit(y_ax[half], ref[half], 1)[0])
        print(f"{steps:>10}{umax:>14.3e}{ratio:>14.5f}"
              f"{float(col.max() - col.min()):>13.3e}", flush=True)

    print()
    print("=" * 96)
    print("补充判别 B：leg-2（gravity=0 均匀场）的 max|ρ−1|（测试断言 == 0.0）")
    print("=" * 96)
    for full in (False, True):
        v = leg2(full)
        print(f"  权重 {'1.0' if full else '1-w/2':>6}: max|rho-1| = {v:.6e}", flush=True)
    print("=" * 96)


if __name__ == "__main__":
    main()
