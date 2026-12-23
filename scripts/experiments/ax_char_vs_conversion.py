"""char 产率–转化率曲线：LBM vs OF 的 Y_solid ↔ char/m0 轨迹（与时间、温度历史解耦的化学计量判据）。

动机：long_oftransport 的 char/m0 = 0.2028 vs OF 0.2302（0.88×）但 te 对齐（0.98×），
且 d(char)/d(lost) 从 0.0003 单调升到 0.6495 ⇒ 差距不是「一个错误的产率常数」。
把两边都改写成 **剩余固相分数 vs 已生成 char** 的曲线，就能判别：
  · 曲线整体下移 = 分支比例（wood→char 计量）天生偏低；
  · 只在高转化段下移 = 后期 char 被气化/二次反应吃掉，或中间体（OF 的 char1 / LBM 的
    intermediate）残余没转成 char。
只读物后处理，零新算力。

用法：python _tmp/char_vs_conversion.py [--lbm <sampling_dir>]... [--of <mass_yields.csv>]...
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

M0_LBM_FALLBACK = None


def of_curve(path: Path):
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")]
    a = np.array([[float(x) for x in ln.split(",")] for ln in lines[1:]])
    t, y_solid, char1, char, gas = a[:, 0], a[:, 5], a[:, 7], a[:, 8], a[:, 9]
    return t, y_solid, char, char1, gas


def lbm_curve(d: Path):
    def s(key):
        p = d / f"{key}_S_global_integral.csv"
        ln = [x.strip() for x in p.read_text(encoding="utf-8").splitlines()
              if x.strip() and not x.startswith("#")]
        a = np.array([[float(v) for v in x.split(",")] for x in ln[1:]])
        return a[:, 0], a[:, 1]
    tw, mw = s("wood")
    tc, mc = s("char")
    ti, mi = s("intermediate")
    tt, mt = s("tar")
    tsy, msy = s("syngas")
    m0 = mw[0] + mc[0] + mi[0]
    n = min(len(tw), len(tc), len(ti))
    y_solid = (mw[:n] + mi[:n] + mc[:n]) / m0
    char = mc[:n] / m0
    inter = mi[:n] / m0
    m = min(len(mt), len(msy), len(tw))
    gas = (mt[:m] + msy[:m]) / m0
    return tw[:n], y_solid, char, inter, gas


def report(name, t, y_solid, char, extra, gas, label):
    print(f"\n=== {name}（{label}）===")
    print(f"{'t[s]':>7} {'Y_solid':>8} {'char/m0':>8} {'extra/m0':>9} {'gas/m0':>8} "
          f"{'X=1-Y':>7} {'char/X':>7} {'d char/d X':>11}")
    n = len(t)
    X = 1.0 - y_solid
    for k in range(n):
        if k % max(1, n // 16) and k != n - 1:
            continue
        dcdX = np.nan
        if k > 0 and X[k] - X[k - 1] > 1e-9:
            dcdX = (char[k] - char[k - 1]) / (X[k] - X[k - 1])
        print(f"{t[k]:7.1f} {y_solid[k]:8.4f} {char[k]:8.4f} {extra[k]:9.5f} {gas[k]:8.4f} "
              f"{X[k]:7.4f} {char[k]/X[k] if X[k] > 1e-9 else float('nan'):7.4f} {dcdX:11.4f}")
    # 在若干固定转化率上插值 char/m0（把时间轴换掉，直接比化学计量）
    grid = [0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.784, 0.8, 0.9, 0.9848]
    order = np.argsort(X)
    vals = [float(np.interp(x, X[order], char[order])) for x in grid]
    print("  char/m0 @ X: " + "  ".join(f"{x:.4f}->{v:.4f}" for x, v in zip(grid, vals)))
    return grid, vals


def main(argv):
    lbm_dirs, of_files = [], []
    i = 0
    while i < len(argv):
        if argv[i] == "--lbm":
            lbm_dirs.append(Path(argv[i + 1])); i += 2
        elif argv[i] == "--of":
            of_files.append(Path(argv[i + 1])); i += 2
        else:
            i += 1
    ref = None
    for f in of_files:
        t, y, c, c1, g = of_curve(f)
        ref = report(f.parent.parent.name + "/" + f.parent.name, t, y, c, c1, g, "OF")
    for d in lbm_dirs:
        t, y, c, i_, g = lbm_curve(d)
        cur = report(d.name, t, y, c, i_, g, "LBM")
        if ref is not None:
            print("  Δchar = LBM − OF：", "  ".join(
                f"{x:.4f}->{c_ - o:+.4f}" for x, c_, o in zip(cur[0], cur[1], ref[1])))


if __name__ == "__main__":
    main(sys.argv[1:])
