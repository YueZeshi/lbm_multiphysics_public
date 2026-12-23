"""Park 2010 开炉+辐射基准: 3 格式产率 vs 参考数据 (data/reference/park2010_yields.csv)。

用法: python scripts/analyze_park_open.py [OUT_DIR]
输出: 对比表 + output_park/park_compare.csv
注: 本基准颗粒 R=3mm/45s 与 Park 26mm/数千秒不同 — 产率绝对值不可直接比,
比较的是开炉工况下三格式一致性 + 与 Park 879K 参考的偏差方向/量级。
OF 对标: 另输出 porGasiFoam macro-TGA 实跑锚点 (判据与本脚本一致: char 达终值 90%
→ 453.3s@688K, char/m0@end 0.2302；879K 盘内无结果), 见
data/reference/zuk2022_tga_reference.md — LBM 的 te_90 按 char_mf
达到 90% 终值的时间估计, 供时间尺度对照 (颗粒尺度不同, 非直接相等)。
"""
import csv
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "output_park")
REF = os.path.join(REPO, "data", "reference", "park2010_yields.csv")

FMTS = ["2d", "ax", "3d"]

# porGasiFoam macro-TGA 锚点: {T_wall: (te_s, char_final)}。
# 688K = OF **实跑**曲线（benchmarks/of8/macroTGA_688K-full3D/yields.csv），且 te 按
# 本脚本同判据取（char 达自身终值 90%）= 453.3 s（wedge 腿 431.5 s）；char/m0@end
# = 0.2302（wedge 0.2275）。重算：python scripts/cases/of_macro_tga_anchors.py
# 旧值 591 s / 0.27 = Zuk 论文 "Y_char=1" 图读数 / Park 实验值，与本脚本判据不同口径。
# 879K：盘内无 OF 结果（None）—— 论文读数 280 s 不可复核。
# 注：本基准颗粒 R=3mm/45s，时间尺度与 25.4mm 球不同，只做量级对照不做等值判据。
ZUK_MACRO_TGA = {688: (453.3, 0.2302), 879: (None, None)}


def load_ts(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def te_90_from_ts(rows):
    """按 char_mf 达到其 90% 终值的时间估计热解完成时间 (s)。"""
    fin = max((r["char_mf"] for r in rows), default=0.0)
    if fin <= 0:
        return None, fin
    target = 0.9 * fin
    for r in rows:
        if r["char_mf"] >= target:
            return r["t"], fin
    return rows[-1]["t"], fin


def main():
    # Park 参考 (六温度, 638-879K)
    ref = {}
    with open(REF, newline="") as f:
        for r in csv.DictReader(f):
            ref[int(r["temp_k"])] = (float(r["char_mf"]), float(r["tar_mf"]), float(r["gas_mf"]))
    rc, rt, rg = ref[879]
    print("Park 2010 参考 (实验, 25.4mm 球): " +
          "  ".join(f"{t}K:char={ref[t][0]:.2f}" for t in sorted(ref)))
    print(f"Park 2010 参考 @879K: char={rc:.3f} tar={rt:.3f} gas={rg:.3f}\n")

    print(f"{'fmt':>4} {'conv':>8} {'char_mf':>8} {'tar_mf':>8} {'gas_mf':>8} "
          f"{'TS_c':>7} {'Δchar':>8} {'Δtar':>8} {'Δgas':>8} {'te_90(s)':>9}")
    out_rows = []
    for fmt in FMTS:
        ts_path = os.path.join(OUT, f"{fmt}_timeseries.csv")
        fin_path = os.path.join(OUT, f"{fmt}_final.json")
        if not os.path.exists(ts_path):
            print(f"{fmt:>4} (无数据)")
            continue
        with open(fin_path) as f:
            fin = json.load(f)
        m = fin["final_masses_kg"]
        m0 = fin["initial_wood_kg"]
        # 开炉核算: 逃逸挥发物 (outlet_flux 累计) 并入 tar/gas 产率 。
        esc = fin.get("escaped_masses_kg", {})
        char = m["char"] / m0
        tar = (m["tar"] + esc.get("tar", 0.0)) / m0
        gas = (m["syngas"] + esc.get("syngas", 0.0)) / m0
        te90, char_fin = te_90_from_ts(load_ts(ts_path))
        print(f"{fmt:>4} {fin['conversion']:8.3f} {char:8.3f} {tar:8.3f} {gas:8.3f} "
              f"{fin['TS_center_K']:7.1f} {char-rc:+8.3f} {tar-rt:+8.3f} {gas-rg:+8.3f} "
              f"{te90:>9.2f}"
              + (f"  [escaped tar={esc.get('tar',0.0)/m0:.3f} gas={esc.get('syngas',0.0)/m0:.3f}]"
                 if esc else ""))
        out_rows.append({"fmt": fmt, "conv": fin["conversion"], "char": char,
                         "tar": tar, "gas": gas, "TS_c": fin["TS_center_K"],
                         "dchar": char - rc, "dtar": tar - rt, "dgas": gas - rg,
                         "esc_tar": esc.get("tar", 0.0) / m0,
                         "esc_gas": esc.get("syngas", 0.0) / m0,
                         "te_90_s": te90})
    with open(os.path.join(OUT, "park_compare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n对比表 -> {os.path.join(OUT, 'park_compare.csv')}")
    print("注: 颗粒 R=3mm/45s vs Park 26mm/数千秒 — 绝对产率不可直接比; "
          "关注三格式一致性 (开炉无失控) 与偏差方向。")

    # Zuk macro-TGA (OF) 对标目标
    print("\n--- OF 对标: porGasiFoam macro-TGA 25.4mm 球（判据 char→90% 终值）---")
    print(f"{'T_wall':>6} {'OF te(s)':>9} {'OF char':>8} {'LBM te_90(s)':>12} 注")
    for tw, (te_of, ch_of) in sorted(ZUK_MACRO_TGA.items()):
        row = next((r for r in out_rows if r is not None), None)
        lbm_te = f"{row['te_90_s']:.1f}" if row else "-"
        lbm_ts = f"{row['TS_c']:.0f}" if row else "-"
        te_s = f"{te_of:>9.1f}" if te_of is not None else f"{'无结果':>9s}"
        ch_s = f"{ch_of:>8.4f}" if ch_of is not None else f"{'-':>8s}"
        print(f"{tw:>6} {te_s} {ch_s} {lbm_te:>12}  "
              f"LBM TS_c={lbm_ts}K (R=3mm/45s 颗粒) vs OF 25.4mm 球 —— 仅量级对照")
    print("参考: data/reference/zuk2022_tga_reference.md (Table 9/10 + Fig.9/10 目标)")


if __name__ == "__main__":
    main()
