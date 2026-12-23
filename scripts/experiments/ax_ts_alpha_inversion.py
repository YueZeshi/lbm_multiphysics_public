"""由「颗粒自身探针序列」反演固相有效径向扩散率 α_eff —— 剖面缺陷的独立判别器。

思路（不依赖辐射标定、不依赖 LBM/OF 任何一方实现）：
  取 r=12.2 mm 的近表面探针作为 Dirichlet 边界，把均匀 305 K 初值的球坐标纯导热
  ∂T/∂t = α(∂²T/∂r² + (2/r)∂T/∂r) 向内积分，用**唯一未知数 α** 同时去拟合
  中心 (r≈0) 与中段 (r=6.25 mm) 两条实测/计算轨迹。两靶一参 ⇒ 过约束，
  拟合好坏本身就是「径向输运是否等效于单一扩散率」的判据。

为什么要它：§5 的病灶是「中心过热、剖面过平」，而候选解释（辐射沉积深度、
气固换热 hΣ、对流、α_g 通道）里只有**合并有效扩散率**是形状的一阶控制变量。
若 OF 反演出 ~2.2e-7、我们基线反演出 ~3.2e-7（= 配置算术值），
剖面缺口即完全归因传输 口径，无需等 600 s 长腿。

已知局限（结论时须带）：
  - 边界取在 r=12.2 mm 而非表面 12.7 mm：忽略 0.5 mm 外壳（~4 % 半径）的热阻与沉积；
  - 忽略内部反应源（M1 吸热 / M3 放热）与孔隙率演化 ⇒ 拟合窗口默认截到 t=150 s
    （Y_solid≈0.90、转化 <10 %），并另报 t=60/100 的窗口敏感性；
  - 两温度相（TS/TF）在紧耦合极限下才等效单一 α：我们的气固交换时标
    ρcp_s/hΣ = 9.45 s、OF 5.7 s，量级相同 ⇒ 对**比较**两方是公平近似。

用法：
  python scripts/experiments/ax_ts_alpha_inversion.py            # OF 两方 + 已完成的 ax 腿
  python scripts/experiments/ax_ts_alpha_inversion.py --tmax 100
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R_B = 0.0122          # Dirichlet 边界所在半径（探针位置，非颗粒表面 0.0127）
T0 = 305.0            # 初值（Zuk Table 10）


def read_pair(path: Path) -> tuple[np.ndarray, np.ndarray]:
    # ax 采样文件 = 1 行 # 注释 + 1 行表头 `t,<name> (K)`；genfromtxt 的 skip_header 先于
    # comments 生效（会吃掉 # 行而把表头当数据 → NaN），故统一按「丢弃非有限行」清洗。
    a = np.genfromtxt(path, delimiter=",", comments="#", encoding="utf-8")
    a = np.atleast_2d(a)
    a = a[np.isfinite(a[:, 0])]
    return a[:, 0].astype(float), a[:, 1].astype(float)


def of_traces(level: str, source: str) -> dict[str, np.ndarray]:
    fp = ROOT / "data/reference/park_macro_tga" / level / source / "temperature_probes_1s.csv"
    a = np.genfromtxt(fp, delimiter=",", comments="#", encoding="utf-8")
    t = a[:, 0].astype(float)
    return {"t": t, "surf": a[:, 6].astype(float), "mid": a[:, 5].astype(float),
            "center": a[:, 4].astype(float)}


def lbm_traces(sampling: Path) -> dict[str, np.ndarray]:
    """ax 采样腿（1 s 探针同名异体）：equator r12.2mm / mid r6.25mm / centre。"""
    t, surf = read_pair(sampling / "Ts_r12_2mm_point.csv")
    _, mid = read_pair(sampling / "Ts_r6_25mm_point.csv")
    _, ctr = read_pair(sampling / "TS_center_point.csv")
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0)
    return {"t": grid, "surf": np.interp(grid, t, surf),
            "mid": np.interp(grid, t, mid), "center": np.interp(grid, t, ctr)}


def solve(alpha: float, tb: np.ndarray, Tb: np.ndarray, t_eval: np.ndarray,
          nr: int = 122) -> tuple[np.ndarray, np.ndarray]:
    """球坐标显式积分：返回 (中心, 中段 r=6.25mm) 在 t_eval 上的温度。"""
    r = np.linspace(0.0, R_B, nr)
    dr = r[1] - r[0]
    T = np.full(nr, T0)
    mid_i = int(round(0.00625 / dr))
    dt = 0.2 * dr * dr / alpha
    out_c, out_m = np.empty_like(t_eval), np.empty_like(t_eval)
    k = 0
    t_now, t_end = tb[0], t_eval[-1]
    T = np.where(np.isclose(r, R_B), np.interp(t_now, tb, Tb), T)
    while t_now < t_end - 1e-9:
        step = min(dt, t_end - t_now)
        lap = np.zeros_like(T)
        lap[1:-1] = ((T[2:] - 2 * T[1:-1] + T[:-2]) / dr**2
                     + (T[2:] - T[:-2]) / (2 * r[1:-1] * dr) * 2.0)
        lap[0] = 3.0 * (T[1] - T[0]) / dr**2          # r=0 对称（L'Hopital）
        T = T + step * alpha * lap
        T[-1] = np.interp(t_now + step, tb, Tb)       # Dirichlet 外边界
        t_now += step
        while k < len(t_eval) and t_now >= t_eval[k] - 1e-9:
            out_c[k], out_m[k] = T[0], T[mid_i]
            k += 1
    return out_c[:k], out_m[:k]


def _rms(a: float, tr, t_ev, c_obs, m_obs) -> float:
    c, mm = solve(a, tr["t"], tr["surf"], t_ev)
    return float(np.sqrt(np.mean((c - c_obs) ** 2 + (mm - m_obs) ** 2)))


def fit_alpha(tr: dict[str, np.ndarray], tmax: float,
              coarse: np.ndarray, refine: int = 21) -> dict:
    """粗扫 + 括号内细化。

    只用固定对数栅格会把 α_best 量化到相邻栅格点（步长 ~11 %），曾据此误判
    「两方反演值逐位相同」；细化后 ± 栏给出该次拟合的可辨识半宽。
    """
    m = tr["t"] <= tmax
    t_ev, c_obs, m_obs = tr["t"][m], tr["center"][m], tr["mid"][m]
    rms_c = np.array([_rms(a, tr, t_ev, c_obs, m_obs) for a in coarse])
    i = int(np.argmin(rms_c))
    lo, hi = coarse[max(i - 1, 0)], coarse[min(i + 1, len(coarse) - 1)]
    grid = np.logspace(np.log10(lo), np.log10(hi), refine)
    rms = np.array([_rms(a, tr, t_ev, c_obs, m_obs) for a in grid])
    j = int(np.argmin(rms))
    best_a, best_rms = float(grid[j]), float(rms[j])
    half = abs(float(np.log10(grid[min(j + 1, refine - 1)] / grid[max(j - 1, 0)])) / 2)
    c, mm = solve(best_a, tr["t"], tr["surf"], t_ev)
    return {"alpha": best_a, "rms": best_rms,
            "pm_pct": float((10 ** half - 1) * 100),
            "rms_center": float(np.sqrt(np.mean((c - c_obs) ** 2))),
            "rms_mid": float(np.sqrt(np.mean((mm - m_obs) ** 2)))}


def selfcheck(tmax: float, scan: np.ndarray) -> None:
    """仪器自检：用正演器自己造已知 α 的轨迹再反演，给出恢复偏差。

    界驱动 = OF of3d 的表面探针（与真实数据同幅度、同速率的非单调 Dirichlet 历史），
    因此恢复误差涵盖了离散（nr=122 显式）+ 拟合度量 + 边界截断的全部仪器噪声。
    """
    tr0 = of_traces("688K", "of3d")
    m = tr0["t"] <= tmax
    t_ev = tr0["t"][m]
    print(f"\n自检（正演→反演，t<={tmax:g} s，边界=OF of3d 表面探针）")
    print(f"{'α_true':>12s} {'α_fit':>12s} {'偏差':>8s} {'RMS':>8s}")
    for a_true in (1.0e-7, 2.2e-7, 3.23e-7, 4.7e-7):
        c, mm = solve(a_true, tr0["t"], tr0["surf"], t_ev)
        syn = {"t": t_ev, "surf": np.interp(t_ev, tr0["t"], tr0["surf"]),
               "center": c, "mid": mm}
        b = fit_alpha(syn, tmax, scan)
        dev = b["alpha"] / a_true - 1
        print(f"{a_true:12.3e} {b['alpha']:12.3e} {dev:+8.1%} {b['rms']:8.3f}")


def main() -> None:
    tmax = 150.0
    argv = sys.argv[1:]
    if "--tmax" in argv:
        i = argv.index("--tmax")
        tmax = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    legs = sorted((ROOT / p for p in argv if not p.startswith("--")), key=lambda p: p.name)
    scan = np.logspace(np.log10(0.6e-7), np.log10(9.0e-7), 13)
    if "--selfcheck" in argv:
        selfcheck(tmax, scan)
        return
    if not legs:
        legs = [ROOT / "runs" / f"sampling_{n}" for n in
                ("ax688_diag_analyticSphere", "ax688_diag_volumetricSV",
                 "ax688_diag_surf_slowflow", "ax688_diag_surf_ofgas",
                 "ax688_diag_surf_ofgaseps", "ax688_diag_surf_offullgas")]
        legs = [p for p in legs if (p / "Ts_r12_2mm_point.csv").exists()]

    print(f"反演窗口 t<= {tmax:g} s，Dirichlet 边界 r={R_B*1000:g} mm，初值 {T0:g} K")
    print(f"{'序列':38s} {'α_best [m2/s]':>14s} {'±%':>5s} {'RMS':>8s} "
          f"{'RMS_c':>8s} {'RMS_mid':>8s}  备注")
    for name, tr, note in (
        ("OF of3d", of_traces("688K", "of3d"), "参考：源码合并 α=(0.2046+0.044)/1.134e6=2.20e-7"),
        ("OF ofax", of_traces("688K", "ofax"), "OF 轴对称腿（同物性）"),
    ):
        b = fit_alpha(tr, tmax, scan)
        print(f"{name:38s} {b['alpha']:14.3e} {b['pm_pct']:5.1f} {b['rms']:8.2f} "
              f"{b['rms_center']:8.2f} {b['rms_mid']:8.2f}  {note}")
    for p in legs:
        b = fit_alpha(lbm_traces(p), tmax, scan)
        print(f"{p.name:38s} {b['alpha']:14.3e} {b['pm_pct']:5.1f} {b['rms']:8.2f} "
              f"{b['rms_center']:8.2f} {b['rms_mid']:8.2f}  配置算术值见报告 §5(d)")


if __name__ == "__main__":
    main()
