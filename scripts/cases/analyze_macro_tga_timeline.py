"""Macro-TGA 整条曲线时间轴对标: LBM ax vs Park 实验 / OF (Zuk) 锚点。

用法: python scripts/analyze_macro_tga_timeline.py
输入: output_macro_m3_879|688/ax_timeseries.csv (+ 各诊断配置目录)
输出: 控制台对比表 + data/reference/macro_tga_timeline.csv

对标量:
- Y(t) = (wood+intermediate+char)/m0  (固体质量分数, 同 Park Fig.2 / Zuk Fig.9b)
- 关键时间: te_90/te_75/te_50/te_25 (Y 降到 0.9/0.75/0.5/0.25 的时刻)
- TS_c(t): 中心固体温度 (同 Zuk Fig.9a)
- 终态 char 产率

参考锚点 (论文):
- Park Fig.2 实验: 六温度终态 char (0.31/0.27/0.24/0.21/0.19/0.17)
- porGasiFoam 688K: 锚点取自 OF 实跑曲线，按 Y_solid 同判据逐档给（见下方 ZUK 表）。
  论文文字的 te=591s@688K / 280s@879K 是 "首个 Y_char=1" 图读数，与 te_90/te_50
  不同口径，不可直接相除；879 K 盘内无结果，不可复核。
  879K 下中心~800K 约需 ~400s（论文读数）
- 诊断说明: 辐射过强 (S/V=100 全体积 vs Zuk 表面层) 是 LBM 升温偏快主因;
  化学 delay 对初值无震荡 (t=0 无反应产物) 无效。
"""
import csv
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_879 = os.path.join(REPO, "output_macro_m3_879")
OUT_688 = os.path.join(REPO, "output_macro_m3_688")

# 对标目标 = porGasiFoam macroTGA_688K 的**实跑曲线**，判据与本脚本 crossings 一致
# （Y_solid = (wood+char1+char)/m0 的阈值穿越，单位 s；full3D 腿为主，wedge 腿并列）：
#   0.90 -> 199.5 / 156.0   0.75 -> 244.8 / 212.4
#   0.50 -> 320.0 / 292.2   0.25 -> 450.7 / 427.3
#   char/m0@end = 0.2302 / 0.2275；中心探针 Ts@1200 s = 702.4 / 703.4 K
# 重算：python scripts/cases/of_macro_tga_anchors.py
# 879 K 腿盘内无结果 —— 280 s 只是 Zuk 论文 "first time Y_char=1" 的图读数
# （实跑曲线上 ≈ Y_solid<=0.25 一档，非可复现阈值），只作量级参照，不作验收目标。
ZUK = {
    879: ({}, None, "无 OF 结果；论文图读数 te=280s（Y_char=1）"),
    688: ({0.90: 199.5, 0.75: 244.8, 0.50: 320.0, 0.25: 450.7}, 0.2302,
          "OF 实跑 full3D，判据同 Y_solid 阈值"),
}
# Park 实验终态 char 产率 (Fig.2, 六温度)
PARK_CHAR = {638: 0.31, 688: 0.27, 736: 0.24, 783: 0.21, 831: 0.19, 879: 0.17}


def load_ts(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def solid_y_curve(rows):
    """Y(t) = (wood+intermediate+char)/m0 固体质量分数曲线。"""
    m0 = rows[0]["wood"] + rows[0]["intermediate"] + rows[0]["char"]
    return [(r["t"], (r["wood"] + r["intermediate"] + r["char"]) / m0, r["TS_center"]) for r in rows]


def crossing_times(curve):
    """Y 降到各阈值的时间 (线性插值)。"""
    out = {}
    for target in (0.90, 0.75, 0.50, 0.25):
        for i in range(1, len(curve)):
            t0, y0, _ = curve[i - 1]
            t1, y1, _ = curve[i]
            if (y0 >= target >= y1) or (y0 <= target <= y1):
                if y1 != y0:
                    f = (target - y0) / (y1 - y0)
                    out[target] = t0 + f * (t1 - t0)
                    break
        else:
            out[target] = None
    return out


def max_slope(curve):
    """最大 |dY/dt| 及其时刻 (陡降段斜率)。"""
    ms, mt = 0.0, 0.0
    for i in range(1, len(curve)):
        dt = curve[i][0] - curve[i - 1][0]
        if dt > 0:
            s = (curve[i][1] - curve[i - 1][1]) / dt
            if s < ms:
                ms, mt = s, curve[i][0]
    return abs(ms), mt


def t_to_center_T(curve, T_target):
    """中心温度达到 T_target 的时刻 (OF 879K: ~800K@400s)。"""
    for i in range(1, len(curve)):
        if curve[i - 1][2] <= T_target <= curve[i][2]:
            t0, _, T0 = curve[i - 1]
            t1, _, T1 = curve[i]
            if T1 != T0:
                return t0 + (T_target - T0) / (T1 - T0) * (t1 - t0)
    return None


def fmt_t(v):
    return f"{v:6.1f}s" if v is not None else "   N/A"


def analyze_case(name, ts_path, twall):
    rows = load_ts(ts_path)
    curve = solid_y_curve(rows)
    crosses = crossing_times(curve)
    ms, mt = max_slope(curve)
    final_y = curve[-1][1]
    t800 = t_to_center_T(curve, 800.0)
    of_rungs, ch_of, note = ZUK[twall]
    of_char = f"OF 实跑 char {ch_of}" if ch_of is not None else "OF char 无(盘内无 879K 结果)"
    print(f"\n=== {name} (炉温 {twall}K) ===")
    print(f"  终态 Y = {final_y:.4f}   (Park 实验 char {PARK_CHAR[twall]}, "
          f"{of_char})  [{note}]")
    print(f"  te_90={fmt_t(crosses[0.90])}  te_75={fmt_t(crosses[0.75])}  "
          f"te_50={fmt_t(crosses[0.50])}  te_25={fmt_t(crosses[0.25])}")
    print(f"  max|dY/dt| = {ms:.4f}/s @ t={mt:.0f}s")
    print(f"  中心达 800K: {f'{t800:.1f}s' if t800 is not None else '>600s'}")
    ratios = {k: (crosses[k] / of_rungs[k]) if (crosses[k] and k in of_rungs) else None
              for k in (0.90, 0.75, 0.50, 0.25)}
    print("  时间比 LBM/OF（逐档同判据）: " + ", ".join(
        f"te_{int(k * 100)}={f'{v:.2f}x' if v is not None else '-'}"
        for k, v in ratios.items()))
    return {
        "case": name, "T_wall": twall, "final_Y": final_y, "park_char": PARK_CHAR[twall],
        "te_90": crosses[0.90], "te_75": crosses[0.75], "te_50": crosses[0.50],
        "te_25": crosses[0.25], "max_slope": ms, "slope_t": mt, "t_800K": t800,
        "of_te90": of_rungs.get(0.90), "of_te75": of_rungs.get(0.75),
        "of_te50": of_rungs.get(0.50), "of_te25": of_rungs.get(0.25),
        "ratio_te90": ratios[0.90], "ratio_te75": ratios[0.75],
        "ratio_te50": ratios[0.50], "ratio_te25": ratios[0.25],
    }


def main():
    rows = []
    cases = [
        ("LBM 879K 原始", os.path.join(OUT_879, "ax_timeseries.csv"), 879),
        ("LBM 688K 原始", os.path.join(OUT_688, "ax_timeseries.csv"), 688),
        ("879K 无辐射", os.path.join(REPO, "output_macro_norad", "ax_timeseries.csv"), 879),
        ("879K radfix ab180", os.path.join(REPO, "output_macro_radfix", "ax_timeseries.csv"), 879),
        ("879K chem delay30", os.path.join(REPO, "output_macro_delay30", "ax_timeseries.csv"), 879),
        ("879K S/V=40", os.path.join(REPO, "output_macro_sv40", "ax_timeseries.csv"), 879),
    ]
    for name, path, tw in cases:
        if not os.path.exists(path):
            print(f"skip {name}: no {path}")
            continue
        try:
            rows.append(analyze_case(name, path, tw))
        except Exception as e:
            print(f"error {name}: {e}")

    out_csv = os.path.join(REPO, "data", "reference", "macro_tga_timeline.csv")
    if not rows:
        print(f"\n无可分析用例（输入目录都不存在）——保留 {out_csv} 不覆盖")
        return
    # encoding="utf-8" is explicit: without it the locale default (cp936 on a
    # Chinese Windows) writes GBK bytes, and the case names below carry CJK
    # ("LBM 879K 原始"), so the committed CSV would be unreadable elsewhere.
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n时间轴对标表 -> {out_csv}")


if __name__ == "__main__":
    main()
