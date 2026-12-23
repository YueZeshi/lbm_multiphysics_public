"""径向有效扩散率 D_eff/D vs 子步数 m —— 检验 d_lu>1/4 的径向-FV 子循环是否**过交付面通量**。

为什么要问这一条（，OF 对标 §5(e) 反演的三点和（e）表）：
  反演出的固相有效径向扩散率相对「本腿自己的 LTE 算术值 (Σκ)/(Σρcp)」——
    α_g=1e-4  (d_lu=0.40 ⇒ TF 子步 m=2)  4.784e-7 = 算术 3.226e-7 的 **1.483×**
    α_g=4.4e-5 (d_lu=0.176 ⇒ m=1)         2.543e-7 = 算术 2.633e-7 的 **0.966×**
    α_g=1.76e-5(d_lu=0.070 ⇒ m=1)         2.324e-7 = 算术 2.354e-7 的 **0.988×**
  ⇒ **唯一的超算术腿正是唯一进 m=2 子步的腿**。α_g 与子步机制在宏观腿里是混淆的
  （两者同在 d_lu=1/4 处切换），所以必须离开宏观算例、在纯导热夹具上直接测
  **径向**通量交付率。

既有覆盖只测过**轴向**：`test_ax_scalar_subcycle` 在 d_lu=0.4/m=2 上拟合 z 正弦模
得 D_eff/D=0.987 —— 但轴向通道走普通流送，**不经**径向-FV 重写，因此那个 0.987
对径向通道没有任何约束力。本探针补的正是这个洞。

夹具：整盘固体、z 均匀（纯径向）、无流动/无化学/无辐射、无源；初始条件取柱坐标
无流壁基模 J0(3.8317·r/R)（`J0'=0` 于壁），其衰减速率解析 = D·(3.8317/R)²。
只改 **DT**（D、DX、模数 λ 全部不动）⇒ 解析参考在各腿间逐字相同，D_eff/D 随 m
的变化不可能来自几何。格点色散也排除：基模 k_lu=λ/nr=0.147 rad/格，
相对色散 ~d_lu·k_lu²/12 ≤ 4.5e-4（远小于要判的 48 %）。

**窗口按物理衰变定长**（第一版按固定步数=700 是设计缺陷：D=5e-5、R=13 mm、
λ=3.8317 ⇒ τ=R²/(Dλ²)=0.230 s，而 t_end=n_steps·dt 从 0.175 s(dt=0.25ms) 到
3.5 s(dt=5ms) 跨 20 倍 ⇒ 小 dt 腿只跑到 0.8τ，信号被一个**逐步**落地瞬态接管，
读数表现为 D_eff/D ∝ 1/dt 的假象——m=1 四腿 R²=0.21（拟合无意义）、
m≥2 腿 R²=0.94…0.99 即其签名）。现取 n_steps ≈ 4τ/dt，并只拟合后 75 %
（让落地瞬态与离散基模里的高阶模成分衰掉）。


用法：
    python scripts/experiments/ax_radial_deff_substep_probe.py [d_lu ...]
"""
import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ax_ts_effective_diffusivity_probe import build  # 复用求解器构造

NR, NZ = 26, 4
J0_ROOT = 3.8317059702075125          # 柱坐标基模：J0'(λR)=0
BASE_DLUS = (0.05, 0.10, 0.20, 0.24, 0.26, 0.30, 0.40, 0.60, 1.00)
TAU_TARGET = 4.0                      # 每腿跑的解析衰变时长（τ = R²/(Dλ²)）
FIT_FROM = 0.25                       # 丢前 25 %：落地瞬态 + 离散基模的高阶模污染


def j0(x):
    term = np.ones_like(np.asarray(x, dtype=float))
    s = term.copy()
    for k in range(40):
        term = term * -(x * x) / (4.0 * (k + 1) * (k + 1))
        s = s + term
    return s


def run(d_lu, dt, dx=5e-4, sample=200):
    """在给定 d_lu（=D·dt/dx²，D 与 dx 固定）下测径向基模衰减率 ⇒ D_eff。

    初值约定照抄已验收的 `ax_ts_effective_diffusivity_probe`（两处都是踩过的坑）：
    ①**直接写归一化 S**（base 0.1 ≈ 470 K）而不是物理温度——S 走 `get_normalized_value`
      会把 O(1) 的数当成 O(1) K，落在 Trange 下限被钳平 ⇒ 表观「扩散停了」；
    ②**TF_S = TS_S**：气固温差恒 0 ⇒ 换热驱动项恒 0，测到的只是纯输运。
    """
    alpha = d_lu * dx * dx / dt
    s, _ = build(NR, NZ, dx, dt, d_lu)
    R = s.nr * dx
    rc = (np.arange(s.nr) + 0.5) * dx
    mode = j0(J0_ROOT * rc / R)
    vol = 2.0 * np.pi * rc * dx * dx                    # 轴对称体积权重
    prof = (0.1 + 0.02 * mode)[:, None] * np.ones((1, s.nz))
    grid = prof.astype(np.float32)
    s.init_field(s.TS_S, 0.0)
    s.TS_S.from_numpy(grid)
    s.init_field(s.TF_S, 0.0)
    s.TF_S.from_numpy(grid)                             # TF≡TS ⇒ 换热驱动恒 0
    s.init_simulation()
    s.set_time_lattice(1.0)
    m = int(s._scalar_substep_counts()["TS"])

    # 无流壁基模：τ = R²/(D λ²)，与 dt 无关 ⇒ n_steps 由 τ/dt = (nr/λ)²/d_lu 定
    tau = R * R / (alpha * J0_ROOT ** 2)
    n_steps = max(200, int(round(TAU_TARGET * tau / dt)))
    denom = float(np.sum(mode * mode * vol))

    def amp():
        S = s.TS_S.to_numpy()[:, 0]                     # z 均匀 ⇒ 取一列
        return float(np.sum((S - S.mean()) * mode * vol) / denom)

    ts, amps = [], []
    stride = max(1, n_steps // sample)
    for k in range(1, n_steps + 1):
        s.step()
        if k % stride:
            continue
        ts.append(k * dt)
        amps.append(amp())
    ts, amps = np.asarray(ts), np.asarray(amps)
    g = ts >= FIT_FROM * ts[-1]                          # 拟合窗口（后 75 %）
    g &= np.abs(amps) > 1e-5 * np.abs(amps[0])           # f32 噪声地板以下不入拟合
    slope, icpt = np.polyfit(ts[g], np.log(np.abs(amps[g])), 1)
    resid = np.log(np.abs(amps[g])) - (slope * ts[g] + icpt)
    ss = np.sum((np.log(np.abs(amps[g])) - np.log(np.abs(amps[g])).mean()) ** 2)
    r2 = 1.0 - float(np.sum(resid ** 2) / ss)
    rate = -slope                                       # = D_eff (λ/R)²
    d_eff = rate * R * R / (J0_ROOT ** 2)
    # 无拟合对照：窗口两端振幅比 vs 解析预测
    decay_meas = float(abs(amps[0]) / abs(amps[-1]))
    decay_pred = float(np.exp(-alpha * (J0_ROOT / R) ** 2 * (ts[-1] - ts[0])))
    # 奇偶检验：子步/记账若留下逐步交替，逐格读数会显出交替符号或跳变
    parity = []
    for _ in range(6):
        s.step()
        parity.append(amp())
    return {"d_lu": d_lu, "m": m, "ratio": d_eff / alpha, "r2": r2,
            "n_fit": int(g.sum()), "t_end": float(ts[-1]), "tau": tau,
            "decay_meas": decay_meas, "decay_pred": decay_pred,
            "parity": np.diff(parity) / abs(parity[0]),
            "n_steps": n_steps}


def main():
    ti.init(arch=ti.cpu)
    dx, d0 = 5e-4, 0.20                                 # 固定 D ≡ d_lu=0.20 @ dt=1e-3
    alpha = d0 * dx * dx / 1e-3
    dlus = tuple(float(x) for x in sys.argv[1:]) or BASE_DLUS
    tau = (dx / J0_ROOT) ** 2 * NR * NR / alpha          # τ = R²/(Dλ²)，与 dt 无关
    print(f"固定 D={alpha:.3e} m2/s, DX={dx:g} m, nr={NR}, R={NR * dx * 1e3:.1f} mm；"
          f"只改 dt ⇒ d_lu 跨 m=1/2 边界\n"
          f"窗口 = {TAU_TARGET:.0f}τ (τ=R²/Dλ²={tau:.4f} s)，拟合后 "
          f"{100 - FIT_FROM * 100:.0f}%\n")
    print(f"{'d_lu':>7} {'dt[ms]':>7} {'m':>3} {'D_eff/D':>9} {'fit R2':>8} "
          f"{'npts':>5} {'steps':>6} {'振幅比 测/预':>16} {'奇偶抖动':>10}  备注")
    for d_lu in dlus:
        r = run(d_lu, dt=d_lu * dx * dx / alpha, dx=dx)
        note = "窗口内（无子步）" if r["m"] == 1 else f"子步 m={r['m']}"
        if d_lu == 0.40:
            note += "  ← 生产 TF 落点（α_g=1e-4）"
        print(f"{d_lu:7.3f} {d_lu * dx * dx / alpha * 1e3:7.3f} {r['m']:3d} "
              f"{r['ratio']:9.4f} {r['r2']:8.5f} {r['n_fit']:5d} {r['n_steps']:6d} "
              f"{r['decay_meas']:6.2f}/{r['decay_pred']:6.2f} "
              f"{np.abs(r['parity']).max():10.2e}  {note}")


if __name__ == "__main__":
    main()
