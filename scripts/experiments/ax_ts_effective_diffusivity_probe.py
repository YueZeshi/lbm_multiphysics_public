"""ax 固相 TS 输运的**有效热扩散率**探针 —— 判定平剖面根因是数值过扩散还是源项错位。

背景（ OF 对标）：ax macro-TGA 688 K 腿固相径向剖面比 OF 平 2 倍
（t=30 s：LBM 心 325.8 / 表 384.3 = ΔT 58.5 K，OF 306.5 / 427.0 = 120.5 K），
表面冷 43 K、中心热 19 K。Arrhenius（Ea=148 kJ/mol）对 43 K 的响应 ≈ 100 倍
速率差 ⇒ te/char 全错。全场 VTK 最小二乘（`ax_solid_energy_ledger.py`）给出
α_implied/α_config = 1.31→1.55（且 R² 后期转负 ⇒ 两元模型不完全可信）。
本探针**无源项、无化学、无辐射、u=0**，只用解析本征模的衰减率直接测 α_eff，
把「数值过扩散」与「源项/边界错位」彻底分开。

两条独立测量：
  · **轴向**：周期 z 盒 + 初始 sin(2π m z/Lz)，振幅按 exp(−α k² t) 衰减 ⇒ 斜率/K²。
    改变 m（波长）⇒ 若是格色散（正常）则 α_eff(k) 随 k→0 回到 1；
    若 k→0 仍偏离 ⇒ 系统性缺陷（闭合/源权重/量纲）。
  · **径向**：整盘固体 + 高斯环，⟨r²⟩ 线性增长，d⟨r²⟩/dt = 4α（柱坐标二阶矩恒等式）。
    直接测生产几何尺度（R≈25 格，与 park_macro 球半径同量级）上的径向扩散。

生产格子参数：DX=5e-4, DT=1e-3, α=2.168e-7 ⇒ D_lu = α·DT/DX² = 8.67e-4
（τ=0.5026、ω=1.990 —— 正是 AGENTS 记载「ω 钳位曾把 wood TS 放大 4.9×」的同族量级）。

用法：
    python scripts/experiments/ax_ts_effective_diffusivity_probe.py            # 默认 D_lu=8.67e-4
    python scripts/experiments/ax_ts_effective_diffusivity_probe.py 0.05       # 控制组
"""
import sys

import numpy as np
import taichi as ti

from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

T_REF, T_SCALE = 300.0, 1700.0     # 归一化 S = (T - T_REF)/T_SCALE（扩散线性，不影响比值）
DX_PHYS, DT_PHYS, ALPHA_PHYS = 5e-4, 1e-3, 2.168e-7


def build(nr, nz, dx, dt, d_lu):
    """构造一个 u=0、无化学无辐射的纯导热 ax 求解器；D_lu 为格子扩散数。"""
    from LBM.LBM_ax import LBM2DAxialSolver
    alpha = d_lu * dx * dx / dt          # 物理扩散率，使 D_lu 精确等于目标值
    s = LBM2DAxialSolver(Lx=float(nr) * dx, Ly=float(nz) * dx, nz=nz, dx=dx, dt=dt,
                         isThermal=True, isChemical=False, isPoro=False,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 1e-3
    s.rho.fill(1.0)
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_thermal_diff(alpha)
    s.set_fluid_thermal_diff(alpha)
    for face in range(4):
        s.set_TS_BC(face, BC.zeroGradient)
        s.set_TF_BC(face, BC.zeroGradient)
    s.solid.fill(1.0)                    # TS 输运以 solid>0 为门
    if hasattr(s, "v"):
        s.v.fill(0.0)
    return s, alpha


def amp_axial(s, nz, m):
    """sin(2π m z/Lz) 模的投影振幅（体积加权 r-平均，z 在格点上，Lz = nz·dx）。"""
    arr = s.TS_S.to_numpy()
    r = (np.arange(arr.shape[0]) + 0.5)
    prof = (arr * r[:, None]).sum(axis=0) / r.sum()
    phase = 2.0 * np.pi * m * np.arange(nz) / nz
    return float(2.0 * (prof * np.sin(phase)).mean())


def moment_radial(s, nr, dx, base):
    """(⟨r²⟩, 库存) —— 权重 2πr·dx²（交错 r_field）；扣除基线只留扰动包。"""
    arr = s.TS_S.to_numpy()
    nr = arr.shape[0]
    r = (np.arange(nr) + 0.5) * dx
    prof = arr.mean(axis=1) - base          # 场在 z 向均匀 ⇒ 取 z 平均即径向剖面
    w = r * prof
    m0 = float(w.sum())
    return float((w * r * r).sum() / m0), m0


def fit_slope(x, y):
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = A @ coef - y
    r2 = 1 - resid.var() / max(y.var(), 1e-30)
    return float(coef[1]), float(r2)


def run_axial(d_lu, dx, dt, nz=68, nr=5, tag=""):
    s, alpha = build(nr, nz, dx, dt, d_lu)
    nr, nz = s.nr, s.nz          # 求解器可能加 padding（nr = 请求值 + 1）
    # 正弦本征模要求 z 面**周期**标量 BC（zeroGradient 会反射 ⇒ sin 不是本征模，
    # 投影衰减率被混模污染 —— 首轮实测 α_eff/α 随 k 乱跳即此因）
    for face in (2, 3):
        s.set_TS_BC(face, BC.periodic)
        s.set_TF_BC(face, BC.periodic)
    print(f"\n=== 轴向本征模衰减  D_lu={d_lu:.3e}  dx={dx:g} dt={dt:g}  nz={nz} nr={nr} {tag}")
    for m in (1, 2, 4, 8):
        k_lu = 2.0 * np.pi * m / nz          # 1/格（dx 归一）
        # 目标：衰减到 e^-1 需要 ~1/(D_lu k²) 步；上限 4e4 步
        n_steps = int(min(4.0e4, max(2000.0, 1.2 / (d_lu * k_lu**2))))
        every = max(1, n_steps // 24)
        prof = np.full((nr, nz), 0.1, dtype=np.float32)   # 基线 S=0.1（460 K）避开 Trange 下限钳制
        prof += 0.02 * np.sin(2.0 * np.pi * m * np.arange(nz) / nz)[None, :]
        s.init_field(s.TS_S, 0.0)
        s.TS_S.from_numpy(prof)
        s.init_field(s.TF_S, 0.0)
        s.TF_S.from_numpy(prof)           # TF=TS ⇒ 换热驱动 (Tf−Ts) 恒 0
        s.init_simulation()
        ts, amps = [], []
        for step in range(1, n_steps + 1):
            s.step()
            if step % every == 0:
                ts.append(step * dt)
                amps.append(amp_axial(s, nz, m))
        ts = np.array(ts)
        a = np.abs(np.array(amps))
        good = a > a.max() * 1e-3
        slope, r2 = fit_slope(ts[good], np.log(a[good]))
        # amp ∝ exp(−α k² t)，k = k_lu/dx ⇒ α = −slope·dx²/k_lu²
        alpha_eff = -slope * dx * dx / k_lu**2
        print(f"  m={m:<2} λ={nz/m:5.1f}格  k_lu={k_lu:.4f}  steps={n_steps:6d} "
              f"α_eff={alpha_eff:.4e}  α_eff/α={alpha_eff/alpha:.4f}  R²={r2:.5f}")


def run_radial(d_lu, dx, dt, nr=30, nz=9, tag=""):
    s, alpha = build(nr, nz, dx, dt, d_lu)
    nr, nz = s.nr, s.nz
    r = (np.arange(nr) + 0.5) * dx
    R = nr * dx
    r0, sig = 0.55 * R, 0.12 * R
    base = 0.1                                   # 避开 Trange 下限钳制（扩散线性，不影响衰减率）
    grid = np.tile((base + 0.02 * np.exp(-0.5 * ((r - r0) / sig) ** 2))[:, None],
                   (1, nz)).astype(np.float32)
    s.init_field(s.TS_S, 0.0)
    s.TS_S.from_numpy(grid)
    s.init_field(s.TF_S, 0.0)
    s.TF_S.from_numpy(grid)
    s.init_simulation()
    n_steps = int(min(3.0e4, 0.35 * (0.45 * nr) ** 2 / (4.0 * d_lu)))   # 格子单位：增长 ≤0.35·(0.45R)²
    every = max(1, n_steps // 24)
    ts, m2 = [], []
    print(f"\n=== 径向二阶矩增长  D_lu={d_lu:.3e}  dx={dx:g} dt={dt:g}  nr={nr} nz={nz} {tag}")
    for step in range(1, n_steps + 1):
        s.step()
        if step % every == 0:
            v, _ = moment_radial(s, nr, dx, base)
            ts.append(step * dt)
            m2.append(v)
    ts = np.array(ts)
    m2 = np.array(m2)
    slope, r2 = fit_slope(ts, m2)
    alpha_eff = slope / 4.0          # 柱坐标二阶矩恒等式 d⟨r²⟩/dt = 4α
    print(f"  ⟨r²⟩: {m2[0]:.3e} → {m2[-1]:.3e} m²   d⟨r²⟩/dt={slope:.4e} m²/s"
          f"  ⇒ α_eff={alpha_eff:.4e}  α_eff/α={alpha_eff/alpha:.4f}  R²={r2:.5f}"
          f"   (steps={n_steps})")


def main():
    ti.init(arch=ti.cpu)
    d_lu = float(sys.argv[1]) if len(sys.argv) > 1 else ALPHA_PHYS * DT_PHYS / DX_PHYS**2
    print(f"目标 D_lu = {d_lu:.4e}（生产 park_macro_ax：α={ALPHA_PHYS:.3e}, DT={DT_PHYS:g}, DX={DX_PHYS:g}）")
    run_axial(d_lu, DX_PHYS, DT_PHYS, tag="[物理单位]")
    run_radial(d_lu, DX_PHYS, DT_PHYS, tag="[物理单位]")
    run_axial(d_lu, 1.0, 1.0, tag="[dx=dt=1 同 D_lu ⇒ 格子尺度不变性对照]")
    run_radial(d_lu, 1.0, 1.0, tag="[dx=dt=1 同 D_lu ⇒ 格子尺度不变性对照]")


if __name__ == "__main__":
    main()
