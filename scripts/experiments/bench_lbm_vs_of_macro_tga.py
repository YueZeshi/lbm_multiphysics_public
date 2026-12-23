"""LBM ↔ porousGasificationFoam macro-TGA 同判据对标（六炉温，数据在库内）。

数据源 = `data/reference/park_macro_tga/`（anchors.csv + 原样失重/产率序列 +
1 s 温度探针），生成器 `scripts/cases/import_park_macro_tga_benchmark.py`。
判据与锚点同源：`crossing()` = 线性插值首穿越，与
`scripts/cases/of_macro_tga_anchors.py` 逐字一致，因此本脚本产出的 LBM 数字可以
与 OF 的 of3d/ofax 锚点**直接同列比较**（旧脚本把 LBM 判据 vs 论文图读数混用的
毛病即此）。

LBM 侧读 `sampling_*` 目录（runner 的 sampling 输出）：
  - `wood_S / intermediate_S / char_S` 全局积分 → 固相质量轨迹
  - `TS_center / TS_surface` 点探针 → 固相温度轨迹
OF 侧几何对应：of 探针 r = 0 / 6.25 / 12.2 mm（球半径 12.7 mm，**中截面/赤道面**），故
LBM 的 `TS_center` ↔ `Ts_solid_center`；`TS_surface`（配置里在轴线上 z=0.029 的顶极点）
**不是** OF 的表面探针对应位——有赤道径向探针（`Ts_r6_25mm` / `Ts_r12_2mm`）时自动改用它。

用法：
    .venv/Scripts/python.exe scripts/experiments/bench_lbm_vs_of_macro_tga.py \
        sampling_ax_zukrad_sep --level 688 --label ax-zukrad-sep
    # 多个目录并列：再给一个位置参数即可
    .venv/Scripts/python.exe ... sampling_A --level 879 sampling_B
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
from reference import load_park_macro_tga_anchors  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # Windows cp936 控制台下中文表格
    sys.stdout.reconfigure(encoding="utf-8")

SPECIES = ("wood", "intermediate", "char")
# 与 OF 锚点表同判据的档位（Y_solid 与 wood 两族）
YS_RUNGS = (0.90, 0.75, 0.50, 0.25)
WOOD_RUNGS = (0.50, 0.10, 0.01)
TRAJ_TIMES = (30, 60, 120, 180, 240, 300, 360, 420, 480, 540, 600)


def read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    """读两类 CSV → (列名, 数值数组)：

    - LBM sampling：第 2 行是表头（`t (s),wood_S`），第 1 行是 `#,` 元信息注释。
    - 入库 OF 数据：列名写在 `#` 注释里（`# time_s, T_gas_center_K, ...`），
      正文纯数值。
    """
    if not path.exists():
        raise FileNotFoundError(str(path))
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    comments = [l[1:].strip() for l in lines if l.startswith("#")]
    body = [l for l in lines if not l.startswith("#")]
    ncols = len(body[0].split(","))
    names: list[str] = []
    for c in comments:  # 注释里挑「切出来恰好 ncols 个合法标识符」的那一行
        parts = [p.strip() for p in c.split(",")]
        if len(parts) == ncols and all(p.replace("_", "").isalnum() and p[:1].isalpha()
                                       for p in parts):
            names = parts
            break
    if not names:  # 退而求其次：正文首行是表头
        names = [p.strip() for p in body[0].split(",")]
        body = body[1:]
    cols = np.array([[float(v) for v in r.split(",")] for r in body], dtype=float)
    return names, cols


def crossing(t: np.ndarray, y: np.ndarray, thr: float) -> float | None:
    """线性插值首穿越（向下穿 thr 或向上穿 thr 都算），与 OF 锚点脚本同定义。"""
    for i in range(1, len(y)):
        a, b = y[i - 1], y[i]
        if (a >= thr > b) or (a < thr <= b):
            return float(t[i - 1] + (thr - a) / (b - a) * (t[i] - t[i - 1]))
    return None


def interp(t: np.ndarray, y: np.ndarray, tq) -> float | None:
    if len(t) == 0 or tq < t[0] or tq > t[-1]:
        return None
    return float(np.interp(tq, t, y))


def load_lbm(sampling_dir: Path) -> dict[str, object]:
    """LBM sampling 目录 → 固相质量/温度轨迹（SI：kg、s、K）。"""
    spec = {}
    for name in SPECIES:
        p = sampling_dir / f"{name}_S_global_integral.csv"
        if p.exists():
            _, col = read_csv(p)
            spec[name] = (col[:, 0], col[:, 1])
    if "wood" not in spec:
        raise SystemExit(f"{sampling_dir}: 缺 wood_S_global_integral.csv，无法定标固相质量")
    probes = {}
    for name in ("TS_center", "TS_surface", "TF_center", "TF_surface"):
        p = sampling_dir / f"{name}_point.csv"
        if p.exists():
            _, col = read_csv(p)
            probes[name] = (col[:, 0], col[:, 1])
    # 中截面（赤道面）三半径探针：OF 的 "surface" 探针在 r=12.2 mm 的**赤道面**上，
    # 而配置的 TS_surface 在轴线上 z=0.029（顶极点）——极点/轴列正是 ax 处理与孔隙气
    # 贯通流影响最大的地方，故有赤道探针时一律用赤道读数对标 OF。
    for name, fname in (("TS_mid", "Ts_r6_25mm"), ("TS_equator", "Ts_r12_2mm"),
                        ("TF_equator", "Tg_r12_2mm")):
        p = sampling_dir / f"{fname}_point.csv"
        if p.exists():
            _, col = read_csv(p)
            probes[name] = (col[:, 0], col[:, 1])
    if "TS_equator" in probes:
        probes["TS_surface"] = probes["TS_equator"]
    t, wood = spec["wood"]
    solid = wood.copy()
    for key in ("intermediate", "char"):
        if key in spec:
            t2, y2 = spec[key]
            solid = solid + np.interp(t, t2, y2, left=y2[0], right=y2[-1])
    char = np.zeros_like(solid)
    if "char" in spec:
        t2, y2 = spec["char"]
        char = np.interp(t, t2, y2, left=y2[0], right=y2[-1])
    m0_wood, m0_solid = float(wood[0]), float(solid[0])
    return {
        "t": t, "solid": solid, "wood": wood, "char": char,
        "m0_solid": m0_solid, "m0_wood": m0_wood, "probes": probes,
    }


def load_of(level: int, source: str) -> dict[str, object]:
    """入库的 OF/实验序列 → 同结构（缺列留 None，不造零）。"""
    d = ROOT / "data" / "reference" / "park_macro_tga" / f"{level}K"
    out: dict[str, object] = {}
    for fname in ("mass_yields.csv", "temperature_probes_1s.csv"):
        fp = d / source / fname
        if not fp.exists():
            continue
        header, cols = read_csv(fp)  # 第 0 列恒为 time_s，其余列与表头同序
        for k, name in enumerate(header):
            if k > 0:
                out[name] = (cols[:, 0], cols[:, k])
    return out


def lbm_anchors(run: dict[str, object]) -> dict[str, float | None]:
    t = run["t"]
    ys = run["solid"] / run["m0_solid"]
    wf = run["wood"] / run["m0_wood"]
    a: dict[str, float | None] = {}
    for thr in YS_RUNGS:
        a[f"te_Ys_{int(round(thr * 100)):03d}"] = crossing(t, ys, thr)
    for thr in WOOD_RUNGS:
        key = {0.50: "te_wood_050", 0.10: "te_wood_010", 0.01: "te_wood_001"}[thr]
        a[key] = crossing(t, wf, thr)
    a["char_m0_end"] = float(run["char"][-1] / run["m0_solid"])
    # OF 同判据（of_macro_tga_anchors.py:58 = crossing(char, 0.90·char[-1])）。
    # 该档以「本方记录末值」为基准 ⇒ 窗口必须覆盖 OF 锚点本身（of3d 453 s / ofax 444 s），
    # 否则短窗口会把仍在陡升的 char 末值当渐近值，产出 0.33x 这类假比值（150 s 诊断腿即此）。
    a["te_char_090"] = crossing(t, run["char"], 0.90 * float(run["char"][-1])) \
        if t[-1] >= 460.0 else None
    a["y_solid_end"] = float(ys[-1])
    a["t_end_s"] = float(t[-1])
    for label, key in (("TS_center", "Ts_center_end_K"), ("TS_surface", "Ts_surface_end_K")):
        probe = run["probes"].get(label)
        a[key] = float(probe[1][-1]) if probe else None
    return a


def fmt(v, width=9, digits=1) -> str:
    if v is None:
        return " " * (width - 3) + "—"
    return f"{v:>{width}.{digits}f}"


def report(label: str, run: dict[str, object], level: int, anchors: dict) -> None:
    la = lbm_anchors(run)
    print(f"\n{'=' * 78}\n{label}  vs  porousGasificationFoam macro-TGA {level} K"
          f"    （t_end={la['t_end_s']:.0f} s, m0_solid={run['m0_solid']:.4e} kg）")
    rows = [
        ("te_Ys_090", "Y_solid<=0.90 [s]"), ("te_Ys_075", "Y_solid<=0.75 [s]"),
        ("te_Ys_050", "Y_solid<=0.50 [s]"), ("te_Ys_025", "Y_solid<=0.25 [s]"),
        ("te_wood_050", "wood<=50%   [s]"), ("te_wood_010", "wood<=10%   [s]  ← LBM te"),
        ("te_wood_001", "wood<=1%    [s]"),
        ("te_char_090", "char<=90%终值 [s]"),
        ("char_m0_end", "char/m0 终值      "), ("y_solid_end", "Y_solid 终值      "),
    ]
    print(f"{'判据':<20}{'LBM':>9}{'of3d(旧)':>9}{'ofax(v26)':>9}{'exp':>9}   LBM/of3d(旧) LBM/ofax")
    for key, text in rows:
        of = [anchors.get((level, s), {}).get(key) for s in ("of3d", "ofax", "experiment")]
        lbm = la.get(key)
        r3 = f"{lbm / of[0]:6.2f}x" if (lbm and of[0]) else "     -"
        r2 = f"{lbm / of[1]:6.2f}x" if (lbm and of[1]) else "     -"
        dg = 3 if key in ("char_m0_end", "y_solid_end") else 1
        print(f"{text:<20}{fmt(lbm, digits=dg)}{fmt(of[0], digits=dg)}{fmt(of[1], digits=dg)}"
              f"{fmt(of[2], digits=dg)}   {r3:>10} {r2:>8}")
    for key, text in (("Ts_center_end_K", "TS_center@end [K]"),
                      ("Ts_surface_end_K", "TS_surface@end[K]")):
        print(f"{text:<20}{fmt(la.get(key))}   （OF 同刻探针值见下方轨迹表）")


def trajectories(label: str, run: dict[str, object], of: dict, level: int,
                 sources: tuple[str, ...] = ("of3d", "ofax")) -> None:
    t = run["t"]
    ys_lbm = run["solid"] / run["m0_solid"]
    wf_lbm = run["wood"] / run["m0_wood"]
    tc = run["probes"].get("TS_center")
    ts = run["probes"].get("TS_surface")
    print(f"\n--- {label} ↔ OF 轨迹（同刻对比；— = 该侧记录窗口外）  {level} K")
    hdr = f"{'t[s]':>6}{'Ys_LBM':>8}{'Ys_of3d':>9}{'Ys_ofax':>9}" \
          f"{'wood_LBM':>10}{'Ts_c_LBM':>10}"
    for s in sources:
        hdr += f"{'Ts_c_' + s:>10}{'Ts_s_' + s:>10}"
    print(hdr)
    for tq in TRAJ_TIMES:
        row = f"{tq:>6.0f}{fmt(interp(t, ys_lbm, tq), 8, 3)}"
        for s in sources:
            seq = of.get(s, {}).get("m_total_m0")
            row += fmt(interp(*seq, tq) if seq else None, 9, 3)
        row += fmt(interp(t, wf_lbm, tq), 10, 3)
        row += fmt(interp(*tc, tq) if tc else None, 10, 1)
        for s in sources:
            c = of.get(s, {}).get("Ts_solid_center_K")
            su = of.get(s, {}).get("Ts_solid_surface_K")
            row += fmt(interp(*c, tq) if c else None, 10, 1)
            row += fmt(interp(*su, tq) if su else None, 10, 1)
        print(row)
    t_end = float(t[-1])
    if ts and tc:
        parts = [f"LBM {fmt(interp(*ts, t_end) - interp(*tc, t_end), 7, 1)}"]
        for s in sources:
            su, c = of.get(s, {}).get("Ts_solid_surface_K"), of.get(s, {}).get("Ts_solid_center_K")
            if su and c:
                parts.append(f"{s} {fmt(interp(*su, t_end) - interp(*c, t_end), 7, 1)}")
        print(f"    t={t_end:.0f} s 处 ΔT(表-心) [K]:  " + "   ".join(parts)
              + "   （径向温差 ≈ 热惯量/导热的直接读数：偏大=内部导热欠或表面过热）")


def radial_table(label: str, run: dict[str, object], of: dict, level: int,
                 sources: tuple[str, ...]) -> None:
    """中截面（赤道面）固相径向剖面 vs OF 同位三探针（r=0 / 6.25 / 12.2 mm）。

    ΔT(表−心) 是形状判据：与上面 te/char 的幅值判据正交——幅值对（时间平移）能同时
    压住两个，剖面只有导热/沉积位置能对，两者一起才区分「输运算子错」与「热输入错」。
    """
    probes = run["probes"]
    if "TS_equator" not in probes or "TS_mid" not in probes:
        print(f"\n--- {label}: 无中截面径向探针（Ts_r6_25mm / Ts_r12_2mm），跳过剖面表")
        return
    t = run["t"]
    print(f"\n--- {label} 中截面固相 Ts [K]（r=0 / 6.25 / 12.2 mm）  {level} K")
    print(f"{'t[s]':>6}{'LBM_c':>8}{'LBM_mid':>9}{'LBM_eq':>8}{'LBM_dT':>8}"
          + "".join(f"{s + '_c':>10}{s + '_eq':>10}{s + '_dT':>9}" for s in sources))
    for tq in TRAJ_TIMES:
        c = interp(t, probes["TS_center"][1], tq)
        m = interp(t, probes["TS_mid"][1], tq)
        e = interp(t, probes["TS_equator"][1], tq)
        if c is None:
            continue
        row = (f"{tq:>6.0f}" + fmt(c, 8) + fmt(m, 9) + fmt(e, 8)
               + fmt(None if e is None else e - c, 8))
        for s in sources:
            oc = of.get(s, {}).get("Ts_solid_center_K")
            oe = of.get(s, {}).get("Ts_solid_surface_K")
            v1 = interp(*oc, tq) if oc else None
            v2 = interp(*oe, tq) if oe else None
            row += fmt(v1, 10) + fmt(v2, 10)
            row += fmt(None if (v1 is None or v2 is None) else v2 - v1, 9)
        print(row)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path, help="sampling_* 目录（可多个）")
    ap.add_argument("--level", type=int, default=688,
                    help="炉温 K（633/688/736/783/831/879）")
    ap.add_argument("--label", default=None, help="表格标题用的腿名")
    args = ap.parse_args(argv)

    anchors = load_park_macro_tga_anchors(level_k=args.level)
    if not anchors:
        raise SystemExit(f"锚点表里没有 {args.level} K —— 先跑 import_park_macro_tga_benchmark.py")
    print("=" * 96)
    print("目标 = Park 实验（target）；OpenFOAM 只是参考（reference），不是验收标准")
    print("OF 参考数据口径（data/reference/park_macro_tga，2026-10-22 更新）：")
    print("  ofax = 上游 pjzuk/porousGasificationFoam @ a9da3e5 / OpenFOAM-v2606 六温度重跑"
          "（0→800 s 统一，替代 2026-09 构建的 R1/R2 两个回归）")
    print("  of3d = 仍是 2026-09 旧构建 ⇒ 陈旧；数据集 README 明令 of3d 不得与 ofax 同表比较")
    print("  ofax m0 = 4.451175e-05 kg（几何初始固相质量）⇒ 只有归一量 m/m0 可比")
    of = {s: load_of(args.level, s) for s in ("of3d", "ofax")
          if (ROOT / "data" / "reference" / "park_macro_tga" / f"{args.level}K" / s).is_dir()}
    for d in args.runs:
        run = load_lbm(d)
        label = args.label or d.name
        report(label, run, args.level, anchors)
        trajectories(label, run, of, args.level, tuple(of))
        radial_table(label, run, of, args.level, tuple(of))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
