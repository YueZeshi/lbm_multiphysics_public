"""Inventory the park3 macro-TGA reference data (authoritative, one row per source).

Why this exists: during the radiation work the same questions were
re-answered from memory twice (which levels have an experimental temperature
curve? which OF data is trustworthy?), and one answer was wrong.  This script
reads the tree and writes the table, so the answer is regenerated, not recalled.

Status column:
  VALID     the source is used in the comparison
  EXCLUDED  the OpenFOAM 3D legs: the user ruled the 3D results wrong,
            so they must never enter a figure
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path("data/reference/park_macro_tga")
LEVELS = (633, 688, 736, 783, 831, 879)
OUT_MD = Path("docs/audit/park3_reference_inventory_2026-10-28.md")
OUT_JSON = Path("docs/audit/park3_reference_inventory_2026-10-28.json")


def read(path: Path):
    names, rows = None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        cells = [c.strip() for c in s.split(",")]
        try:
            rows.append([float(c) for c in cells])
        except ValueError:
            names = cells
    return names, rows


def stat(path: Path, tcol: int, vcol: int):
    if not path.exists():
        return None
    names, rows = read(path)
    if not rows:
        return None
    return {"file": path.name, "rows": len(rows),
            "t0": rows[0][tcol], "t1": rows[-1][tcol],
            "v_first": rows[0][vcol], "v_last": rows[-1][vcol],
            "v_max": max(r[vcol] for r in rows)}


def main() -> None:
    manifest = {}
    man = ROOT / "fig3" / "manifest.csv"
    if man.exists():
        for row in csv.DictReader(man.open(encoding="utf-8")):
            manifest[(int(row["level_K"]), row["probe"])] = row

    lines = ["# park3 macro-TGA 参考数据清单（2026-10-28）", "",
             "自动生成：`PYTHONPATH=src .venv\\Scripts\\python.exe scripts/experiments/"
             "inventory_park3_reference.py`。手改会被覆盖。", "",
             "状态列：**VALID** = 参与对比；**EXCLUDED** = 2026-10-25 用户裁定 OF **3D** 结果错误，"
             "不得进入任何图/表（但文件保留在盘上，不删数据）。", ""]
    table = ["| T (K) | 实验失重 | 实验温度（独立记录） | 实验温度（Fig.3 数字化） | OF ax 失重 | OF ax 温度 | OF 3D |",
             "|---|---|---|---|---|---|---|"]
    data = {}
    for T in LEVELS:
        d = ROOT / ("%dK" % T)
        exp_m = stat(d / "experiment" / ("massdrop_%dK_column.csv" % T), 0, 1)
        exp_t = stat(d / "experiment" / "temperature_park.csv", 0, 2)
        f3c = stat(ROOT / "fig3" / ("park_fig3_T%d_center.csv" % T), 0, 1)
        f3s = stat(ROOT / "fig3" / ("park_fig3_T%d_surface.csv" % T), 0, 1)
        ofax_m = stat(d / "ofax" / "mass_yields.csv", 0, 5)
        ofax_t = stat(d / "ofax" / "temperature_probes_1s.csv", 0, 4)
        of3d_m = stat(d / "of3d" / "mass_yields.csv", 0, 5)
        data[T] = dict(exp_mass=exp_m, exp_temp=exp_t, fig3_center=f3c, fig3_surface=f3s,
                       ofax_mass=ofax_m, ofax_temp=ofax_t, of3d_mass=of3d_m,
                       fig3_peak=manifest.get((T, "center"), {}).get("peak_K"))
        def cell(s, unit=""):
            if not s:
                return "—"
            return "%d 行, %.0f–%.0f s, 末值 %.4g%s" % (s["rows"], s["t0"], s["t1"], s["v_last"], unit)
        def tcell(s):
            if not s:
                return "—"
            return "%d 行, 0–%.0f s, 峰值 %.1f K" % (s["rows"], s["t1"], s["v_max"])
        table.append("| %d | %s | %s | %s | %s | %s | %s |" % (
            T,
            cell(exp_m) if exp_m else "**缺失**",
            tcell(exp_t) if exp_t else "**缺失**",
            tcell(f3c) + ("（+表面 %d 行）" % f3s["rows"] if f3s else ""),
            cell(ofax_m) if ofax_m else "**缺失**",
            tcell(ofax_t) if ofax_t else "**缺失**",
            "EXCLUDED" if of3d_m else "—"))

    notes = ["", "## 读法", "",
             "- **实验温度**有两套来源：`experiment/temperature_park.csv`（独立记录，仅 633/688/879 K）与",
             "  `fig3/park_fig3_T*_center.csv`（Park 2010 Fig.3 矢量 PDF 数字化，六档齐全；几何/校验见 `fig3/README.md`）。",
             "  作图时**优先用 Fig.3 数字化**（六档都在），有独立记录的地方叠一条点线交叉核对。",
             "- **实验失重**：`experiment/massdrop_{T}K_column.csv`，列 `time_s, m_over_m0`。",
             "- **OF ax**：`ofax/mass_yields.csv`（第 6 列 `m_total_m0` ⇒ X = 100(1−m_total_m0)）与",
             "  `ofax/temperature_probes_1s.csv`（列名含 `Ts_solid_center_K` / `Ts_solid_surface_K`；1 s 网格，350 s 后为重采样冻结值）。",
             "- **OF 3D**：与 ax 同结构，但 2026-10-25 用户裁定结果错误 ⇒ **EXCLUDED**，图中不画。",
             "- 单位：温度 K，时间 s，m_over_m0 无量纲。", ""]

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines + table + notes), encoding="utf-8", newline="")
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("\n".join(lines + table))
    print("\nwritten:", OUT_MD, OUT_JSON)


if __name__ == "__main__":
    main()
