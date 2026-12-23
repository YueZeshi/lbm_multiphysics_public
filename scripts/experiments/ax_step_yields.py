"""逐步化学计量：两步固相方案的**每步产率**（OF 的 wood→char1→char vs LBM 的 wood→intermediate→char）。

动机（`_tmp/char_vs_conversion.py` 的读数）：LBM 的 char/m0 落后 OF 的量随转化率变化
（X=0.2 −0.0011 → X=0.70…0.75 −0.0568 → 末帧 −0.0274），**先扩大后收缩** = 二步动力学
的时间滞后特征，而非固定产率常数错。但末值 −0.0274 里有多少是「腿在 600 s 截断」
（OF 的 char1 到 ~900 s 才归零、我们 intermediate 在 600 s 仍剩 1.25 %m0），
有多少是**第二步产率本身偏低**，必须把两边的逐步增量产率各自量出来才能分开。

定义（两边走同一条口径，全部用 m0 归一的质量分数）：
  步 1：y1 = d(char1 或 intermediate)/d(−wood)
  步 2：y2 = d(char)/d(−(char1 或 intermediate))
各自给「峰值前」「峰值后」两段 + 全程最小二乘斜率。只读物后处理。

⚠️ 末行「外推 char 平台」乘的是**步 2 产率 y2**（产率加权外推），不是字面意义的
「剩余 inter 全部变成 char」；全转化上界 = `Y_solid`（= 1 − 其余三相），见报告 §15.d。

本文件可直接 import（`lbm(dir)` / `of(name)` / `report(name, f)` 是纯读函数，无副作用），
命令行报表只在 `__main__` 下打印。

用法：python scripts/experiments/ax_step_yields.py [sampling_目录...]（缺省 = 两条 600 s 长腿）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

REF = Path("data/reference/park_macro_tga/688K")
DEFAULT_LEGS = ["sampling_ax688_long_oftransport", "sampling_ax688_long_analyticSphere"]


def of(name):
    p = REF / name / "mass_yields.csv"
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")]
    a = np.array([[float(x) for x in ln.split(",")] for ln in lines[1:]])
    return {"t": a[:, 0], "wood": a[:, 6], "inter": a[:, 7], "char": a[:, 8],
            "gas": a[:, 9], "span": (a[0, 0], a[-1, 0])}


def lbm(d):
    def s(key):
        p = Path(d) / f"{key}_S_global_integral.csv"
        ln = [x.strip() for x in p.read_text(encoding="utf-8").splitlines()
              if x.strip() and not x.startswith("#")]
        a = np.array([[float(v) for v in x.split(",")] for x in ln[1:]])
        return a[:, 0], a[:, 1]
    t0, w = s("wood")
    _, ch = s("char")
    _, it = s("intermediate")
    _, ta = s("tar")
    _, sy = s("syngas")
    m0 = w[0] + ch[0] + it[0]
    return {"t": t0, "wood": w / m0, "inter": it / m0, "char": ch / m0,
            "gas": (ta[:len(w)] + sy[:len(w)]) / m0, "span": (t0[0], t0[-1])}


def slope(t, num, den, lo, hi):
    """最小二乘 d(num)/d(den) 在 t∈[lo,hi] 上（den 作为自变量，取增量比的最小二乘）。"""
    m = (t >= lo) & (t <= hi) & (den[1:] != den[:-1]) if False else (t >= lo) & (t <= hi)
    n, d = num[m], den[m]
    if len(n) < 3 or np.ptp(d) < 1e-6:
        return float("nan"), len(n)
    # 过原点最小二乘：用相对首点的增量
    dn = n - n[0]
    dd = d - d[0]
    return float((dd * dn).sum() / (dd * dd).sum()), len(n)


def report(name, f):
    t = f["t"]
    # 以 intermediate/char1 峰值时刻为界
    kpk = int(np.argmax(f["inter"]))
    # 步 1 自变量：−wood；因变量 inter（含它自己再消耗，故只在峰值前干净）
    y1, n1 = slope(t, f["inter"], -f["wood"], t[0], t[kpk])
    # 步 2：自变量 −inter，因变量 char（峰值后 inter 单调下降 ⇒ 干净）
    y2, n2 = slope(t, f["char"], -f["inter"], t[kpk], t[-1])
    print(f"\n=== {name}  (t {f['span'][0]:.0f}…{f['span'][-1]:.0f} s, "
          f"inter 峰值 {f['inter'][kpk]:.4f} @t={t[kpk]:.0f} s) ===")
    print(f"  步1 wood→inter   d(inter)/d(−wood) = {y1:.4f}   （{n1} 个采样点，t≤{t[kpk]:.0f} s）")
    print(f"  步2 inter→char   d(char)/d(−inter) = {y2:.4f}   （{n2} 个采样点，t≥{t[kpk]:.0f} s）")
    print(f"  末态 wood={f['wood'][-1]:.5f} inter={f['inter'][-1]:.5f} "
          f"char={f['char'][-1]:.5f} gas={f['gas'][-1]:.5f} "
          f"Σ={f['wood'][-1] + f['inter'][-1] + f['char'][-1] + f['gas'][-1]:.5f}")
    # 外推：剩余 inter 按步 2 产率 y2 折算后的 char 平台（产率加权，非「全转化」）
    print(f"  外推 char 平台（剩余 inter × y2 产率加权）= {f['char'][-1] + y2 * f['inter'][-1]:.5f}")
    # 分段 y2（看第二步产率是否随温度/时间漂移）
    edges = np.linspace(kpk, len(t) - 1, 5).astype(int)
    seg = []
    for a, b in zip(edges[:-1], edges[1:]):
        dd = f["inter"][a] - f["inter"][b]
        dn = f["char"][b] - f["char"][a]
        seg.append(f"[{t[a]:.0f}-{t[b]:.0f}]s={dn/dd if dd > 1e-9 else float('nan'):.4f}")
    print("  步2 分段产率: " + "  ".join(seg))
    return y1, y2


if __name__ == "__main__":
    import sys

    legs = sys.argv[1:] or DEFAULT_LEGS
    print("### OF 参考（同判据锚点数据）")
    for nm in ("of3d", "ofax"):
        report(f"OF {nm}", of(nm))
    print("\n### LBM 腿")
    for lg in legs:
        report(lg, lbm(lg))
