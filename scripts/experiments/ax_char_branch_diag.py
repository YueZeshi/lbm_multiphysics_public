"""一次分支比 b 的离线读法 + 固相温度历史三点表 —— 报告 §18.a 判据仪器的重建版。

背景：§18.a 把 char/m0 缺口写成乘法分解 `char/m0 = γ · b · X_M3`，其中
`b :=` 被消耗木料中走 M2（→char1）的质量份额 `= k2/(k1+k2)`，用同一恒等式对
LBM 与 OF 各算一份，**不需要知道速率基**：

    b(t) = (char1_现存 + char/γ) / (wood_损失),   γ = 0.65

b 与 A/Ea 的整体缩放无关 ⇒ 只有**温度历史**能移动它。灵敏度
`d ln(k1/k2)/dT = (Ea1−Ea2)/(R·T²) = 0.01036 /K`（@600 K，§18.a）把 Δb 换算成
等效 ΔT；换算有两条不同的线性化（比值形式 vs 直接 Δb/b），本脚**两条都打印**并
标明二者相差 1/(1−b) 因子（b≈0.34 ⇒ ≈1.5×；此前硬写的「≈3.1×」是错的，
现按本腿 b 现场打印）。

累计量口径（对账用）：本脚打印的 `b_cum = ΣΔ(char1+char/γ) / ΣΔ(−wood)`（只取
wood 在减少的区间）= 首末割线 = 末帧点值（实测差 <1e-6），与 §18.a 表格里 600 s
那一行**逐位相同**（ax 0.3244 / of3d 0.3541）。§18.a 正文另写的「累计
0.3249 / 0.3549 = 0.9154」比它高 +0.0005/+0.0008；重建时试过的候选口径都不能复现
那一对数——dw 加权的 b_end / 区间中点（给 ax 0.3545 / 0.3556，方向就错）、
den 阈值过滤（0.05…0.9 → 0.3494…0.3271）、窗口截断 T=400…600（0.3267…0.3244）、
等权均值（0.5715）。原始 `_tmp/` 脚本已随工作树丢失、公式无从考证，故以割线口径
为准：差额在 b 的 0.15 %、比值的 0.0007（−8.46 % vs −8.39 %），不改任何结论。

第二块输出 = §18.a 的乘法分解 `char/m0 = γ·b·X_M3`，在**两腿共同覆盖的末时刻**读数
（OF 序列跑到 ~1200 s、ax 长腿常截在 600 s ⇒ 各取末帧会把两个时刻混进同一列：
of3d 在 600 s 是 char 0.2295 / X_M3 0.997，其 1200 s 终值才是 §18.a 表里的 0.2302 /
1.000）。

第三块输出 = §18.a 的三点温度历史表（心 r≈0 / 中 r=6.25 mm / 赤道 r=12.2 mm，
赤道位用 `Ts_r12_2mm` 而非配置里的 `TS_surface`——后者是轴线上顶极点，用它会得到
−33…−49 K 的假「表面过冷」，§18.a 的陷阱记载）。

用法：
    python scripts/experiments/ax_char_branch_diag.py <腿目录> [ref=of3d|ofax]
可选：`--gamma 0.65 --sens 0.01036 --times 120,180,240,300,360,420,480,600`
只读物后处理，无求解器。重建自 `_tmp/ax_char_branch_diag.py`（随
`feat/ax-scalar-mode-simplify` 工作树移除而丢失，那条丢失同时带走了
derivedk/solidK 四条腿的产出，见 `data/benchmark/ax_macro_tga_legs/README.md`）。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REF = Path("data/reference/park_macro_tga/688K")
# LBM 侧探针 → OF 侧列名（OF 列: Ts_solid_center/mid/surface）
PROBES = (("center", "TS_center_point.csv", "Ts_solid_center_K"),
          ("mid", "Ts_r6_25mm_point.csv", "Ts_solid_mid_K"),
          ("equator", "Ts_r12_2mm_point.csv", "Ts_solid_surface_K"))


def _rows(p: Path) -> np.ndarray:
    lines = [ln.strip() for ln in open(p, encoding="utf-8")
             if ln.strip() and not ln.startswith("#")]
    return np.array([[float(v) for v in ln.split(",")] for ln in lines[1:]])


def read_lbm(d: Path) -> dict:
    t = _rows(d / "wood_S_global_integral.csv")[:, 0]
    ph = {}
    for k in ("wood", "intermediate", "char"):
        ph[k] = _rows(d / f"{k}_S_global_integral.csv")[:, 1][:len(t)]
    m0 = ph["wood"][0] + ph["intermediate"][0] + ph["char"][0]
    f = {"t": t, "wood": ph["wood"] / m0, "inter": ph["intermediate"] / m0,
         "char": ph["char"] / m0, "m0": m0, "ts": {}}
    for name, fname, _ in PROBES:
        p = d / fname
        f["ts"][name] = _rows(p) if p.exists() else None
    return f


def read_of(ref: str) -> dict:
    a = _rows(REF / ref / "mass_yields.csv")        # 6=wood 7=char1 8=char (m0 归一)
    tp = REF / ref / "temperature_probes_1s.csv"
    f = {"t": a[:, 0], "wood": a[:, 6], "inter": a[:, 7], "char": a[:, 8],
         "m0": float("nan"), "ts": {}}
    if tp.exists():
        r = _rows(tp)
        # 列序由头注释钉死：0=time 1..3 gas 4..6 solid
        idx_of = {"center": 4, "mid": 5, "equator": 6}
        for probe, _, _ in PROBES:
            f["ts"][probe] = np.column_stack([r[:, 0], r[:, idx_of[probe]]])
    return f


def b_of_series(wood, inter, char, gamma):
    """b(t) 逐帧 + 累计 b_cum = ΣΔn/ΣΔ(−w)（只取 w 在减少的区间）。

    固相序列单调 ⇒ 该比值就是首末割线，即末帧点值 b(末)（实测两者差 <1e-6）；
    它不是「按消耗量加权的 b 均值」（那条口径会给 ax 0.3545，见模块文档串的
    累计量口径段）。"""
    num = inter + char / gamma
    den = wood[0] - wood
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(den > 1e-9, num / den, np.nan)
    dw = -np.diff(wood)
    dn = np.diff(num)
    m = dw > 0
    b_cum = float(dn[m].sum() / dw[m].sum()) if m.any() else float("nan")
    return b, b_cum


def main(argv: list[str]) -> int:
    times = [120.0, 240.0, 300.0, 360.0, 420.0, 480.0, 600.0]
    gamma, s = 0.65, 0.01036
    pos, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--gamma":
            gamma = float(argv[i + 1])
            i += 2
        elif a == "--sens":
            s = float(argv[i + 1])
            i += 2
        elif a == "--times":
            times = [float(x) for x in argv[i + 1].split(",")]
            i += 2
        else:
            pos.append(a)
            i += 1
    if not pos:
        print(__doc__)
        return 2
    leg = Path(pos[0])
    ref_name = pos[1] if len(pos) > 1 else "of3d"
    legs = (("LBM", read_lbm(leg)), (f"OF {ref_name}", read_of(ref_name)))
    cums = {}
    for tag, f in legs:
        b, b_cum = b_of_series(f["wood"], f["inter"], f["char"], gamma)
        cums[tag] = b_cum
        print(f"\n=== {tag}" + (f"  ({leg})" if tag == "LBM" else "") + f"   γ={gamma}")
        print("  t[s]   w/m0    inter   char    b(t)")
        for x in times:
            if x > f["t"][-1]:
                continue
            k = int(np.argmin(np.abs(f["t"] - x)))
            print(f"  {f['t'][k]:5.0f} {f['wood'][k]:7.4f} {f['inter'][k]:7.4f} "
                  f"{f['char'][k]:7.4f} {b[k]:8.4f}")
        print(f"  累计 b（消耗区间割线 = ΣΔn/ΣΔ(−w)，等于末帧点值）= {b_cum:.4f}")
    # §18.a 的乘法分解 char/m0 = γ·b·X_M3，在**两腿共同覆盖的末时刻**上读
    # （OF 序列跑到 ~1200 s、ax 腿常截在 600 s ⇒ 各取自身末帧会把两个时刻混成一列）
    t_ref = min(float(f["t"][-1]) for _, f in legs)
    print(f"\n=== §18.a 乘法分解 char/m0 = γ·b·X_M3  @ t = {t_ref:.0f} s"
          f"（各腿取自身最近帧；X_M3 := char/(γ·b)）")
    print("  腿                        char/m0        b    γ·b(平台)      X_M3")
    for tag, f in legs:
        k = int(np.argmin(np.abs(f["t"] - t_ref)))
        den = f["wood"][0] - f["wood"][k]
        bk = (f["inter"][k] + f["char"][k] / gamma) / den if den > 1e-9 else float("nan")
        print(f"  {tag:<26} {f['char'][k]:9.4f} {bk:9.4f} {gamma * bk:11.4f} "
              f"{f['char'][k] / (gamma * bk):9.4f}")
    # 比值 + 等效 ΔT（两条线性化都给出，避免与归档 §18.a 的换算口径混用）
    b_lbm_cum, cum_ref = cums["LBM"], cums[f"OF {ref_name}"]
    if b_lbm_cum > 0 and cum_ref > 0:
        r_ax, r_of = (1 - b_lbm_cum) / b_lbm_cum, (1 - cum_ref) / cum_ref
        dln_r = math.log(r_ax / r_of)
        print(f"\n=== b 对比：LBM {b_lbm_cum:.4f} vs 参考 {cum_ref:.4f} "
              f"= {b_lbm_cum / cum_ref:.4f}")
        print(f"  比值形式 ΔT_equiv = ln[(1−b)/b 之比] / sens = {dln_r:.5f}/{s} = "
              f"{dln_r / s:+.2f} K")
        print(f"  线性化形式（把 Δb/b 除以 sens；§18.a 的 +8.5 K 属此族口径）= "
              f"{(1 - b_lbm_cum / cum_ref) / s:+.2f} K")
        print(f"  ⚠️ 两者相差 1/(1−b) 因子（本腿 b={b_lbm_cum:.4f} ⇒ "
              f"{1.0 / (1.0 - b_lbm_cum):.2f}×，实测打印比 "
              f"{abs(dln_r / s) / abs((1 - b_lbm_cum / cum_ref) / s):.2f}×）；"
              "引用时写明公式，勿混用。")
    # 三点温度历史表
    by_tag = dict(legs)
    lbm, ref = by_tag["LBM"], by_tag[f"OF {ref_name}"]
    print("\n=== 固相温度历史 [K]（中 = r 6.25 mm，赤道 = r 12.2 mm = OF Ts_solid_surface）")
    print("  t[s]  w/m0 |  ax心   of心     Δ |  ax中   of中     Δ | ax赤道  of赤道     Δ")
    for x in times:
        if x > lbm["t"][-1]:
            continue
        row = f"  {x:5.0f} {np.interp(x, lbm['t'], lbm['wood']):5.3f} |"
        for name, _, _ in PROBES:
            la, ra = lbm["ts"][name], ref["ts"][name]
            if la is None or ra is None:
                row += "   ---    ---    --- |"
                continue
            a = float(np.interp(x, la[:, 0], la[:, 1]))
            o = float(np.interp(x, ra[:, 0], ra[:, 1]))
            row += f" {a:6.1f} {o:6.1f} {a - o:+6.1f} |"
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
