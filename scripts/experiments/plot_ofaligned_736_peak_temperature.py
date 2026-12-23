# -*- coding: utf-8 -*-
"""Visualise the 736 K OF-aligned leg: temperature peaks vs the OF markers.

Role:
    Draw the four-panel figure published as
    ``docs/figures/ax_ofaligned_736_peak_temperature_.png``:
    (a) the LBM temperature traces against the two OF accounts (the scanned
    OpenFOAM axial case ``ofax`` used as the anchor in the report, and the
    digitised paper figure ``fig3``), (b) the peak bars, (c) the conversion
    book, (d) the reading table.

    Every READING in the figure is computed from the run's sampling series
    (via ``park3_of_aligned_compare.analyze()`` -- the same analyzer the
    report's tables use, so figure and table cannot disagree) or read from
    the committed OF reference table
    ``tests/docs/experiments/data/park_macro_tga_reference.csv``; the built-in
    OF row ``park3_of_aligned_compare.OF_AX_736`` supplies the OF account of
    the report's comparison table.  Nothing is typed in by hand.

Callers:
    ````
    §7 (the figure the report credits to this script) and
    ``docs/devlog//.md``.

The user's framing: peak-temperature disagreement is expected (the numerics are
coarse).  The figure therefore shows *both* OF accounts side by side --
``ofax`` (the scanned OpenFOAM axial case used as the anchor in the report) and
``fig3`` (the digitised paper figure) -- which differ from each other by ~165 K,
i.e. the "OF peak" itself is source-dependent, and separates that panel from the
conversion book, which is the part that must agree.

Input (LOCAL run directory, NOT in the repository):
    ``runs/ofaligned_fix2_736/sampling`` -- the run of **** produced
    on the post-fix tree (commit ``31a02eaf``, the tree the report's §6
    readings come from) with::

        .venv\\Scripts\\python.exe scripts/experiments/park3_of_aligned_compare.py run \\
            benchmarks/park3_ax/tscan_oflatt_/ax_T736_park3_oflatt.yaml \\
            --out-dir runs/ofaligned_fix2_736 --end-time 800 --sampling 5

    ``runs/`` is gitignored, so a clean clone does NOT have this input.  The
    script therefore fails LOUDLY -- naming the expected path and the command
    above -- instead of writing an empty figure.

Usage:
    .venv\\Scripts\\python.exe scripts/experiments/plot_ofaligned_736_peak_temperature.py
    .venv\\Scripts\\python.exe scripts/experiments/plot_ofaligned_736_peak_temperature.py ^
        --out runs/ofaligned_736_peak_temperature_compare.png
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from park3_of_aligned_compare import (  # noqa: E402
    OF_AX_736,
    analyze,
    read_series,
)

# The local run directory this figure reads (gitignored -- see the docstring).
RUN = ROOT / "runs" / "ofaligned_fix2_736"
SAMP = RUN / "sampling"
# Committed OF reference table (source "ofax" = the scanned OpenFOAM ax case).
REF = ROOT / "tests" / "docs" / "experiments" / "data" / "park_macro_tga_reference.csv"
# The published figure the report credits to this script (default output).
OUT = ROOT / "docs" / "figures" / "ax_ofaligned_736_peak_temperature_2026-10-22.png"
# Furnace wall temperature of this leg [K] -- a CASE parameter, not a reading.
WALL_K = 736.0
# The OF sample times drawn as markers (the scan's own sample times).
OF_SAMPLE_TIMES = (250, 300, 400, 600)
# The published table prints the typographic minus; the console stays ASCII.
MINUS = "−"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 130,
})


def _round(value: float, nd: int) -> float:
    """Round half-up to ``nd`` decimals (the rounding the published table used)."""
    quantum = Decimal(1).scaleb(-nd)
    return float(Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))


def _fmt(value: float, nd: int) -> str:
    """Format a reading with half-up rounding (the published table's rule)."""
    return str(_round(value, nd))


def _pct(value: float, ref: float) -> float:
    """Relative difference of ``value`` against the reference ``ref`` [%]."""
    return (value - ref) / ref * 100.0 if ref else float("nan")


def _signed_pct(value: float, nd: int = 1) -> str:
    """Signed percentage in the published table's typography (U+2212 minus)."""
    return f"{value:+.{nd}f}".replace("-", MINUS)


def ref(T=736):
    """OF reference rows of the committed table for furnace level ``T``."""
    out = {}
    with io.open(REF, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["T_furnace_K"] == str(T):
                out[(r["source"], r["metric"])] = float(r["value"])
    return out


def _require_run_dir(samp: Path) -> None:
    """Fail loudly (never draw an empty figure) when the input run is absent."""
    if samp.is_dir():
        return
    raise SystemExit(
        f"[ofaligned-plot] missing input run directory: {samp}\n"
        f"[ofaligned-plot] this figure is drawn from a LOCAL run directory; "
        f"runs/ is gitignored, so a clean clone cannot have it.\n"
        f"[ofaligned-plot] re-create it with:\n"
        f"    .venv\\Scripts\\python.exe scripts/experiments/park3_of_aligned_compare.py run \\\n"
        f"        benchmarks/park3_ax/tscan_oflatt_2026-10-20/ax_T736_park3_oflatt.yaml \\\n"
        f"        --out-dir runs/ofaligned_fix2_736 --end-time 800 --sampling 5\n"
        f"[ofaligned-plot] (run of 2026-10-22, post-fix tree 31a02eaf; readings in "
        f"tests/docs/experiments/ax_park3_of_aligned_736_cold_start_2026-10-22.md section 6)"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", default=str(RUN),
                    help="run directory holding the sampling series "
                         "(default: %(default)s)")
    ap.add_argument("--ref", default=str(REF),
                    help="committed OF reference table (default: %(default)s)")
    ap.add_argument("--out", default=str(OUT),
                    help="figure to write (default: the published figure path)")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    samp = run_dir / "sampling"
    _require_run_dir(samp)

    # ── readings, computed from the run's own sampling series ───────────────
    # The published table's precision: 2 decimals for times / percents /
    # temperatures, 4 for the char fraction.
    res = analyze(run_dir, run_dir.name)
    te = _round(res["te_Ys_050_s"], 2)              # s   (y_solid = 0.50 crossing)
    x_end = _round(res["X_end_pct"], 2)             # %
    char_end = _round(res["char_frac_end"], 4)      # -
    tc_peak = _round(res["Tc_peak_K"], 2)           # K   (solid centre probe)
    ts_peak = _round(res["Ts_peak_K"], 2)           # K   (solid surface probe)
    of_te = float(OF_AX_736["te_Ys_050_s"])
    of_x = float(OF_AX_736["X_end_pct"])
    of_char = float(OF_AX_736["char_frac_end"])
    of_tc = float(OF_AX_736["Tc_peak_K"])
    of_ts = float(OF_AX_736["Ts_peak_K"])
    d_te = _pct(res["te_Ys_050_s"], of_te)
    d_x = _pct(res["X_end_pct"], of_x)
    d_char = _pct(res["char_frac_end"], of_char)
    d_ts = _pct(res["Ts_peak_K"], of_ts)
    d_tc = _pct(res["Tc_peak_K"], of_tc)

    m = ref(736)
    t_c, T_c = read_series(samp / "TF_center_point.csv")
    t_s, T_s = read_series(samp / "TF_surface_point.csv")
    t_ss, T_ss = read_series(samp / "TS_surface_point.csv")
    t_w, wood = read_series(samp / "wood_S_global_integral.csv")
    t_i, inter = read_series(samp / "intermediate_S_global_integral.csv")
    t_h, char = read_series(samp / "char_S_global_integral.csv")
    m0 = float(wood[0] + inter[0] + char[0])

    fig = plt.figure(figsize=(13.6, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0])

    # ── (a) temperature traces + the two OF accounts ───────────────────────
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(t_c, T_c, lw=2.2, color="C0", label="LBM 气体中心 $T_c$")
    ax.plot(t_s, T_s, lw=1.4, color="C1", label="LBM 气体表面 $T_s$")
    ax.plot(t_ss, T_ss, lw=1.0, ls="-.", color="C2", label="LBM 固相表面")
    ts = list(OF_SAMPLE_TIMES)
    ax.plot(ts, [m[("ofax", f"T_center_at_{s}s")] for s in ts], "o", ms=8.5,
            mfc="none", mew=1.9, color="C3", label="OF(scan) 中心点")
    ax.plot(ts, [m[("ofax", f"T_surface_at_{s}s")] for s in ts], "s", ms=7,
            mfc="none", mew=1.7, color="C1", label="OF(scan) 表面点")
    ax.plot([m[("ofax", "T_center_peak_t_s")]], [m[("ofax", "T_center_peak_K")]],
            "*", ms=18, color="C3",
            label=f"OF(scan) 中心峰 {m[('ofax','T_center_peak_K')]:.0f} K @ "
                  f"{m[('ofax','T_center_peak_t_s')]:.0f} s")
    ax.plot([m[("fig3_center", "T_center_peak_t_s")]], [m[("fig3_center", "T_center_peak_K")]],
            "*", ms=16, mfc="none", mew=1.6, color="0.45",
            label=f"OF(论文图3 数字化) 峰 {m[('fig3_center','T_center_peak_K')]:.0f} K @ "
                  f"{m[('fig3_center','T_center_peak_t_s')]:.0f} s")
    ax.plot([te], [tc_peak], "D", ms=6.5, color="C0",
            label=f"LBM 中心峰 {tc_peak:.0f} K（贴壁温）")
    ax.axhline(WALL_K, color="0.5", lw=0.8, ls=":")
    of_gap = m[("ofax", "T_center_peak_K")] - m[("fig3_center", "T_center_peak_K")]
    ax.annotate(f"OF 自己的两份读数就差 {of_gap:.0f} K\n"
                f"（扫描表 {m[('ofax','T_center_peak_K')]:.1f} K vs "
                f"论文图 {m[('fig3_center','T_center_peak_K')]:.0f} K）",
                xy=(m[("fig3_center", "T_center_peak_t_s")],
                    m[("fig3_center", "T_center_peak_K")]),
                xytext=(520, 860), fontsize=8.2,
                arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
    ax.set_xlabel("t [s]"); ax.set_ylabel("T [K]")
    ax.set_title(f"温度：LBM 曲线 vs OF 的两份读数（{WALL_K:.0f} K 壁，冷启动 305 K）")
    ax.legend(fontsize=7.4, loc="lower right", ncol=2); ax.grid(alpha=0.25)

    # ── (b) peaks bar ─────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    groups = ["中心峰", "表面峰"]
    lbm = [tc_peak, ts_peak]
    ofscan = [m[("ofax", "T_center_peak_K")], m[("ofax", "T_surface_peak_K")]]
    ofpaper = [m[("fig3_center", "T_center_peak_K")], m[("fig3_surface", "T_surface_peak_K")]]
    x = np.arange(2)
    ax.bar(x - 0.26, lbm, 0.25, label="LBM", color="C0")
    ax.bar(x, ofscan, 0.25, label="OF(scan)", color="C3")
    ax.bar(x + 0.26, ofpaper, 0.25, label="OF(论文图)", color="0.6")
    for i in range(2):
        for off, v in ((-0.26, lbm[i]), (0.0, ofscan[i]), (0.26, ofpaper[i])):
            ax.text(i + off, v + 10, f"{v:.0f}", ha="center", fontsize=7.5, rotation=90)
    ax.set_ylim(690, 1030); ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("峰值温度 [K]"); ax.legend(fontsize=7.5)
    ax.set_title(f"峰值对比：LBM {tc_peak:.0f} K，OF 的两份读数 "
                 f"{m[('fig3_center','T_center_peak_K')]:.0f} / "
                 f"{m[('ofax','T_center_peak_K')]:.0f} K")

    # ── (c) conversion book (must agree) ──────────────────────────────────
    ax = fig.add_subplot(gs[1, :2])
    ax.plot(t_w, wood / m0, lw=2.1, label="wood")
    ax.plot(t_i, inter / m0, lw=1.7, label="intermediate (char1)")
    ax.plot(t_h, char / m0, lw=1.7, label="char")
    ax.plot(t_w, (wood + inter + char) / m0, lw=1.0, ls=":", color="0.3",
            label="y_solid = Σ / m0")
    ax.axhline(0.5, color="0.6", lw=0.8, ls="--")
    ax.axvline(te, color="C0", lw=1.0)
    ax.axvline(of_te, color="C3", lw=1.0)
    # the two x anchors are cosmetic (label placement), the TEXT is computed
    ax.text(206, 0.06, f"te(LBM) {te:.1f}", color="C0", fontsize=8,
            rotation=90, ha="right")
    ax.text(223, 0.06, f"te(OF) {of_te:.1f}", color="C3", fontsize=8, rotation=90)
    ax.text(470, 0.52, "y_solid = 0.5 → te 判据", fontsize=7.5, color="0.4")
    ax.set_xlabel("t [s]"); ax.set_ylabel("m / m0")
    ax.set_title(f"转化账（这部分必须对上）：te 差 {_signed_pct(d_te)} %，"
                 f"X_end 差 {_signed_pct(d_x)} %")
    ax.legend(fontsize=8, loc="center right"); ax.grid(alpha=0.25)

    # ── (d) summary table ─────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    rows = [
        ("指标", "LBM", "OF(scan)", "差"),
        ("te [s]", _fmt(te, 2), _fmt(of_te, 1), f"{_signed_pct(d_te)} %"),
        ("X_end [%]", _fmt(x_end, 2), _fmt(of_x, 2), f"{_signed_pct(d_x)} %"),
        ("char", _fmt(char_end, 4), _fmt(of_char, 4), f"{_signed_pct(d_char)} %"),
        ("Ts 峰 [K]", _fmt(ts_peak, 1), _fmt(of_ts, 1), f"{_signed_pct(d_ts)} %"),
        ("Tc 峰 [K]", _fmt(tc_peak, 1), _fmt(of_tc, 1), f"{_signed_pct(d_tc)} %"),
    ]
    for i, r in enumerate(rows):
        y = 0.88 - i * 0.12
        w = "bold" if i == 0 else "normal"
        ax.text(0.02, y, r[0], fontsize=9, weight=w)
        ax.text(0.44, y, r[1], fontsize=9, weight=w, ha="right")
        ax.text(0.70, y, r[2], fontsize=9, weight=w, ha="right")
        ax.text(0.99, y, r[3], fontsize=9, weight=w, ha="right",
                color=("C3" if r[3].startswith(MINUS + "23") else "0.2"))
    ax.set_title("读数汇总", fontsize=10)

    fig.suptitle("ax Park3 736 K OF 对齐腿（冷启动 305 K，800 s）：峰值温度与转化账",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("wrote", out)
    print("readings (computed from the run's sampling series):")
    for r in rows[1:]:
        # console output stays ASCII (R08: the Windows console is GBK)
        print(f"  {r[0]:12s} LBM {r[1]:>9s}   OF(scan) {r[2]:>9s}   "
              f"{r[3].replace(MINUS, '-')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
