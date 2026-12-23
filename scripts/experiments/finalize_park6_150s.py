"""Build the six-temperature 150 s report bundle (3D poly-κ book vs the drag-matched ax).

Role:
    One command regenerates every table of ``tests/docs/experiments/park6_3d_2026-11-01/README.md`` §7.5:
    the arm table (``X`` / ``TS_surface`` / ``TS_center`` at the common window end), the trend verdicts
    (``compare_park6_trend``), and the residual attribution (``compare_park6_x_vs_tsurface``: which
    temperature explains the conversion offset). Writes ``park6_3d_vs_ax_150s_report.md`` plus the CSVs in
    the evidence directory, and fills the README marker blocks when ``--readme`` is given.

Callers:
    Manual, after ``run_park6_3d_campaign.py --end 150 --tag w150poly --darcy 1e7`` and the matching
    ``run_park6_ax_dar1e7.py --end 150 --tag _narrow --radial-extent 0.0265`` legs exist.

Teeth (R62):
    Refuses to write the report when any requested temperature lacks a 3D or ax leg, unless
    ``--allow-partial`` is passed (then the row is marked ``[缺腿]`` and the exit code is 1).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import compare_3d_vs_ax_park6 as cmp
import compare_park6_trend as trend
import compare_park6_x_vs_tsurface as collapse_mod
import numpy as np
import plot_park6_150s

ROOT = Path(__file__).resolve().parents[2]
EVID = ROOT / "tests/docs/experiments/park6_3d_2026-11-01"
D3_ROOT = ROOT / "runs/park6_3d_2026-11-01_w150poly"
AX_ROOT = ROOT / "runs/park6_ax_2026-11-02_dar1e7_narrow"
TEMPS = (633, 688, 736, 783, 831, 879)

README_START = "<!-- FINALIZE:150S_ARMS -->"
README_END = "<!-- /FINALIZE:150S_ARMS -->"
README_TREND_START = "<!-- FINALIZE:150S_TREND -->"
README_TREND_END = "<!-- /FINALIZE:150S_TREND -->"
README_ATTRIB_START = "<!-- FINALIZE:150S_ATTRIB -->"
README_ATTRIB_END = "<!-- /FINALIZE:150S_ATTRIB -->"
README_EQUIV_START = "<!-- FINALIZE:150S_EQUIV -->"
README_EQUIV_END = "<!-- /FINALIZE:150S_EQUIV -->"


def _rel(path: Path) -> str:
    """Render a path relative to the repo root when possible, else absolute."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _at(leg: dict, key: str, t: float, end: float) -> float:
    """Interpolate one series of a leg at time ``t`` capped by the common ``end``."""
    if "t" not in leg or leg["t"].size == 0:
        return float("nan")
    tc = leg["t"] <= end + 1e-9
    if not tc.any():
        return float("nan")
    y = cmp.conversion(leg) if key == "X" else leg[key]
    return float(np.interp(t, leg["t"][tc], np.asarray(y)[tc]))


def arms_table(temps, d3_root: Path, ax_roots: list[Path], d3_tag: str, end: float) -> tuple[list[str], list[str]]:
    """Arm table: ``X`` / ``TS_surface`` / ``TS_center`` at ``end`` for both formats."""
    rows = [
        f"| T | ax X@{end:g}s [%] | 3D X@{end:g}s [%] | ΔX [pp] | ax TS_s [K] | 3D TS_s [K] | "
        f"ax TS_c [K] | 3D TS_c [K] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    missing: list[str] = []
    for temp in temps:
        d3_dir = cmp.find_dir(d3_root, temp, d3_tag)
        ax_dir, ax = cmp.pick_ax_leg(ax_roots, temp)
        d3 = cmp.load_leg(d3_dir) if d3_dir.is_dir() else {}
        if "t" not in d3 or "t" not in ax:
            rows.append(f"| {temp} | [缺腿] | [缺腿] | — | — | — | — | — |")
            missing.append(f"T{temp}")
            continue
        xa = _at(ax, "X", end, end) * 100.0
        x3 = _at(d3, "X", end, end) * 100.0
        rows.append(
            f"| {temp} | {xa:.5g} | {x3:.5g} | {x3 - xa:+.5g} | {_at(ax, 'TS_surface', end, end):.1f} | "
            f"{_at(d3, 'TS_surface', end, end):.1f} | {_at(ax, 'TS_center', end, end):.1f} | "
            f"{_at(d3, 'TS_center', end, end):.1f} |"
        )
    return rows, missing


def trend_table(temps, d3_root: Path, ax_roots: list[Path], d3_tag: str, end: float, out_dir: Path) -> list[str]:
    """Run ``compare_park6_trend.run`` and render its CSV as a markdown table."""
    args = SimpleNamespace(
        d3_root=str(d3_root), d3_tag=d3_tag, ax_roots=[str(p) for p in ax_roots], temps=list(temps),
        end=end, dt=1.0, rel_rmse_threshold=0.35,
    )
    trend.run(args, out_dir)
    csv_path = out_dir / "park6_3d_vs_ax_trend.csv"
    if not csv_path.is_file():
        return ["_（趋势 CSV 未生成）_"]
    import csv as csv_mod

    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv_mod.DictReader(fh))
    out = ["| T | 序列 | RMSE | 偏差(3D−ax) | rel_rmse | 斜率比 | 判读 |", "|---|---|---|---|---|---|---|"]
    for row in rows:
        out.append(
            f"| {row.get('T')} | {row.get('series')} | {float(row['rmse']):.2f} | "
            f"{float(row['bias_d3_minus_ax']):+.2f} | {float(row['rel_rmse']):.3f} | "
            f"{float(row['slope_ratio']):.3f} | **{row.get('verdict')}** |"
        )
    return out


def attrib_table(temps, d3_root: Path, ax_roots: list[Path], d3_tag: str, end: float) -> list[str]:
    """Collapse table: leftover conversion offset at equal surface / centre temperature."""
    out = [
        "| T | 时间偏差 [pp] | 表面温等温残差 [pp] | 表面温 ratio | 中心温等温残差 [pp] | 中心温 ratio |",
        "|---|---|---|---|---|---|",
    ]
    for temp in temps:
        d3_dir = cmp.find_dir(d3_root, temp, d3_tag)
        ax_dir, _leg = cmp.pick_ax_leg(ax_roots, temp)
        if not d3_dir.is_dir() or not ax_dir.is_dir():
            out.append(f"| {temp} | [缺腿] | — | — | — | — |")
            continue
        d3 = cmp.truncate(cmp.load_leg(d3_dir), end)
        ax = cmp.truncate(cmp.load_leg(ax_dir), end)
        cells = [f"| {temp} |"]
        bias_t = None
        for field, _label in collapse_mod.FIELDS:
            res = collapse_mod.collapse(d3, ax, field)
            if res.get("overlap_K", 0.0) <= 0:
                cells.extend([" — |", " — |"])
                continue
            bias_t = res["bias_time_pp"]
            cells.append(f" {res['rmse_pp']:.2f} | {res['collapse_ratio']:.2f} |")
        cells.insert(1, f" {bias_t:+.2f} |" if bias_t is not None else " 无重叠 |")
        out.append("".join(cells))
    return out


def equiv_table(temps: list[int], d3_root: Path, ax_roots: list[Path], d3_tag: str, end: float) -> list[str]:
    """Render the equivalent-temperature table by delegating to the inversion tool."""
    import subprocess

    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "compare_park6_equiv_temperature.py"),
        "--d3-root", str(d3_root),
        "--d3-tag", d3_tag,
        "--temps", ",".join(str(t) for t in temps),
        "--end", f"{end:g}",
    ]
    for root in ax_roots:
        cmd.extend(["--ax-root", str(root)])
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    rows = [line for line in (proc.stdout or "").splitlines() if line.startswith("|") or line.startswith("mean dT_eff")]
    if not rows:
        return ["[等价温度不可算]", ""]
    return rows


def fill_readme(readme: Path, start: str, end_marker: str, body: list[str]) -> None:
    """Replace the marker block content with ``body`` (headers included inside the block)."""
    text = readme.read_text(encoding="utf-8")
    if start not in text or end_marker not in text:
        raise SystemExit(f"README is missing the marker pair {start} / {end_marker}")
    head, rest = text.split(start, 1)
    _old, tail = rest.split(end_marker, 1)
    readme.write_text(head + start + "\n" + "\n".join(body) + "\n" + end_marker + tail, encoding="utf-8")


def main() -> int:
    """Generate the report and (optionally) fill the README markers."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--d3-root", default=str(D3_ROOT))
    ap.add_argument("--d3-tag", default="3d")
    ap.add_argument("--ax-root", action="append", default=None)
    ap.add_argument("--temps", default=",".join(str(t) for t in TEMPS))
    ap.add_argument("--end", type=float, default=150.0)
    ap.add_argument("--out-dir", default=str(EVID / "poly150_narrow"))
    ap.add_argument("--readme", default=None)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    temps = [int(t) for t in args.temps.replace(" ", ",").split(",") if t]
    ax_roots = [Path(p) for p in (args.ax_root or [str(AX_ROOT)])]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arms, missing = arms_table(temps, Path(args.d3_root), ax_roots, args.d3_tag, args.end)
    trends = trend_table(temps, Path(args.d3_root), ax_roots, args.d3_tag, args.end, out_dir)
    attrib = attrib_table(temps, Path(args.d3_root), ax_roots, args.d3_tag, args.end)
    equiv = equiv_table(temps, Path(args.d3_root), ax_roots, args.d3_tag, args.end)

    report = [
        f"# park6 3D vs 阻力匹配 ax — {args.end:g} s 公共窗口（六温度，多项式导热簿）",
        "",
        f"- 3D 腿根：`{_rel(Path(args.d3_root))}`",
        f"- ax 腿根：`{_rel(ax_roots[0])}`",
        "",
        "## 臂表", *arms, "",
        "## 趋势判据（agree = rel_rmse ≤ 0.35 且 0.5 ≤ slope_ratio ≤ 2）", *trends, "",
        "## 残差归因（等温比较：哪个温度解释了转化差）", *attrib, "",
        "## 等效炉温（把 3D 转化率反演到 ax 的 X_end(T) 曲线上）", *equiv, "",
    ]
    (out_dir / "park6_3d_vs_ax_150s_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {_rel(out_dir / 'park6_3d_vs_ax_150s_report.md')}")

    try:  # figures are optional: the tables above are the deliverable (R68)
        rc_fig = plot_park6_150s.main([
            "--d3-root", str(args.d3_root),
            "--d3-tag", args.d3_tag,
            "--ax-root", str(ax_roots[0]),
            "--temps", args.temps,
            "--end", f"{args.end:g}",
            "--out-dir", str(out_dir),
        ])
        if rc_fig != 0:
            print("figure skipped: no overlapping leg pair", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - never let a plot abort the evidence bundle
        print(f"figure skipped: {exc}", file=sys.stderr)

    if args.readme:
        readme = Path(args.readme)
        fill_readme(readme, README_START, README_END, arms)
        fill_readme(readme, README_TREND_START, README_TREND_END, trends)
        fill_readme(readme, README_ATTRIB_START, README_ATTRIB_END, attrib)
        fill_readme(readme, README_EQUIV_START, README_EQUIV_END, equiv)
        print(f"filled {_rel(readme)}")

    if missing and not args.allow_partial:
        print(f"missing legs: {', '.join(missing)} — refusing to finish (use --allow-partial)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
