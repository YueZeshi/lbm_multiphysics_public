"""气相排出账：把「产气 = 库存 + 排出」写成恒等式检查，用来判别开口面到底排没排。

动机（报告 §17 / §19.7）：ax 的定向 z 开口面历史上把整列标量种群重播成各向同性
平衡态，于是面**报出**一个非零通量却**没有**把输运量送出去。后果是热解气永远
留在盒里（`ax688_long1200_oftransport`：t=1200 s 固相已全转化，gas/m0 仍 0.7913）。
`*_outlet_flux.csv` 的采样器无罪（§17.1），所以只看它会被骗——必须同时看域内
库存。本脚本因此把三条量并排放：

    产量   P(t) = m0 − [wood + intermediate + char](t)        （三相固相损失 = 进气相的质量）
    库存   G(t) = [tar + syngas](t)
    实排   E_real(t) = P(t) − G(t)                            （质量守恒给的，无需边界读数）
    声称   E_claim(t) = 采样器累计面通量（tar + syngas）

判据：`E_real` 应当随时间增长到与载体吞吐同量级；OFF（整列重播）下 `E_real ≈ 0`
而 `E_claim` 照常非零 ⇒ 两者比值就是「报出流但不交付」的直接读数。
`E_real` 含入口再导入（zeroGradient 镜像把出口列的浓度再灌进域内），所以它是
**净**排出，不是出口面单程通量。

只读物后处理，无求解器。m0 用首帧三相固相和（与 `ax_step_yields.py` 同口径）。

用法：
    python scripts/experiments/ax_gas_export_budget.py <sampling_目录|归档腿目录> [...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PHASES_SOLID = ("wood", "intermediate", "char")
PHASES_GAS = ("tar", "syngas")
WINDOWS = (0.25, 0.5, 0.75, 1.0)  # 腿时长的分数分位


def _col(d: Path, fname: str, col: int) -> np.ndarray:
    lines = [ln.strip() for ln in open(d / fname, encoding="utf-8")
             if ln.strip() and not ln.startswith("#")]
    return np.array([float(ln.split(",")[col]) for ln in lines[1:]])


def read(d: Path) -> dict:
    t = _col(d, "wood_S_global_integral.csv", 0)
    sol = np.zeros_like(t)
    for p in PHASES_SOLID:
        sol += _col(d, f"{p}_S_global_integral.csv", 1)[:len(t)]
    gas = np.zeros_like(t)
    for p in PHASES_GAS:
        gas += _col(d, f"{p}_S_global_integral.csv", 1)[:len(t)]
    claim = np.zeros_like(t)
    for p in PHASES_GAS:
        f = d / f"{p}_outlet_outlet_flux.csv"
        if f.exists():
            claim += _col(d, f.name, 2)[:len(t)]  # 第 3 列 = 采样器自算累计
    m0 = sol[0]
    return {"t": t, "m0": m0, "P": m0 - sol, "G": gas, "E_real": (m0 - sol) - gas,
            "E_claim": claim}


def rates(t: np.ndarray, q: np.ndarray, lo: float, hi: float) -> float:
    m = (t >= lo) & (t <= hi)
    if m.sum() < 2 or t[m][-1] - t[m][0] <= 0:
        return float("nan")
    return float(np.polyfit(t[m], q[m], 1)[0])


def report(name: str, d: Path) -> None:
    f = read(d)
    t, m0 = f["t"], f["m0"]
    span = t[-1] - t[0]
    print(f"\n=== {name}  (t {t[0]:.0f}…{t[-1]:.0f} s, m0_solid={m0:.4e} kg) ===")
    print("  t[s]     P/m0     G/m0    E_real/m0   E_claim/m0   real/claim")
    for w in WINDOWS:
        k = max(0, min(len(t) - 1, np.searchsorted(t, t[0] + w * span)))
        er, ec = f["E_real"][k], f["E_claim"][k]
        print(f"  {t[k]:6.0f}  {f['P'][k] / m0:7.4f}  {f['G'][k] / m0:7.4f}   "
              f"{er / m0:8.5f}   {ec / m0:9.5f}   "
              f"{er / ec if abs(ec) > 1e-15 else float('nan'):8.4f}")
    # 窗口率值：三者的时间导数应满足 dP/dt = dG/dt + dE_real/dt（恒等），
    # 判别信息在 dE_real/dt 对 dE_claim/dt。
    print("  窗口率值 [kg/s]      dP/dt        dG/dt      dE_real/dt   dE_claim/dt   real/claim")
    edges = [t[0] + w * span for w in (0.0,) + WINDOWS]
    for a, b in zip(edges[:-1], edges[1:]):
        p, g, r, c = (rates(t, f[k], a, b) for k in ("P", "G", "E_real", "E_claim"))
        print(f"  [{a:6.0f},{b:6.0f}]s {p:11.3e} {g:11.3e} {r:12.3e}  {c:12.3e}   "
              f"{r / c if abs(c) > 1e-18 else float('nan'):7.3f}")
    print(f"  末帧闭合：P = {f['P'][-1]:.5e}  G = {f['G'][-1]:.5e}  "
          f"E_real = {f['E_real'][-1]:.5e}  E_claim = {f['E_claim'][-1]:.5e} kg")
    print(f"  气相停留读数：G/P = {f['G'][-1] / f['P'][-1]:.4f}（=1 表示产出的气一步没走）")


if __name__ == "__main__":
    argv = sys.argv[1:] or ["sampling_ax688_long_offullzh"]
    for a in argv:
        p = Path(a)
        if not (p / "wood_S_global_integral.csv").exists():
            print(f"!! {a}: 没有 wood_S_global_integral.csv —— 跳过一个目录（不猜数）")
            continue
        report(a, p)
