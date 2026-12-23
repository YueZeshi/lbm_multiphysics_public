#!/usr/bin/env python
"""Plot the 688 K ax macro-TGA benchmark: OF + Park anchors + the ax legs.

Every series is read through `ax_h300_of_compare.py` itself (the te crossings,
the char/char1 invariant, the T_eff inversion), so the figure and that reader's
table cannot drift apart.  Pure post-processing: no JIT, no solver import.

    .venv/Scripts/python.exe scripts/experiments/plot_ax_h300_688_bench.py \\
        [--branch eq15post] [--out PATH]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_h300cmp", ROOT / "scripts" / "experiments" / "ax_h300_of_compare.py")
CMP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CMP)

LEVEL = 688
ARCHIVE_BRANCHES = ("base", "eq15")
COLORS = {"OF/of3d": "#7f7f7f", "OF/ofax": "#b0b0b0", "LBM/base": "#c44e52",
          "LBM/eq15": "#4c72b0", "LBM/now": "#1a7f37", "Park/exp": "#dd8452",
          "LBM/178mm": "#8172b3"}


def load(branches):
    series, rows = {}, []
    for name in CMP.OF_SOURCES:
        s = CMP.of_series(LEVEL, name)
        if s is not None:
            series[f"OF/{name}"] = s
    for br in list(ARCHIVE_BRANCHES) + list(branches):
        s = CMP.leg_series(f"h300T{LEVEL:g}{br}")
        if s is not None:
            series[f"LBM/{br}"] = s
            if br in branches:
                COLORS[f"LBM/{br}"] = "#1a7f37"
    if not series:
        raise SystemExit("no leg series found; run ax_h300_bench_688.py first")
    t_match = min(float(s["t"][-1]) for s in series.values())
    for name in CMP.OF_SOURCES:
        if f"OF/{name}" in series:
            s = series[f"OF/{name}"]
            rows.append(CMP.row_from(f"OF/{name}", s["t"], s["wood"], s["char1"],
                                     s["char"], s["m0"], t_match))
    for br in list(ARCHIVE_BRANCHES) + list(branches):
        if f"LBM/{br}" in series:
            s = series[f"LBM/{br}"]
            rows.append(CMP.row_from(f"LBM/{br}", s["t"], s["wood"], s["char1"],
                                     s["char"], s["m0"], t_match, s.get("TS_center"),
                                     outlet=s))
    park_s = CMP.s_invariant(CMP.PARK_CHAR_YIELD[LEVEL], 0.0)
    rows.append({"leg": "Park/exp", "char_final_extrap": CMP.PARK_CHAR_YIELD[LEVEL],
                 "s": park_s, "T_eff_K": CMP.teff_from_s(park_s)})
    ch, c1 = CMP.LEGACY_178MM_YIELD[LEVEL]
    rows.append({"leg": "LBM/178mm", "char_frac": ch, "char1_frac": c1,
                 "char_final_extrap": ch + CMP.CHAR_FRACTION * c1,
                 "s": CMP.s_invariant(ch, c1),
                 "T_eff_K": CMP.teff_from_s(CMP.s_invariant(ch, c1))})
    return series, rows, t_match


def panel_wood(ax, series, rows, head):
    for name, s in series.items():
        ax.plot(s["t"], s["wood"] / s["m0"],
                lw=2.2 if name == head else 1.3, color=COLORS.get(name, "k"),
                label=name, zorder=3 if name == head else 2)
    for lvl, lab in ((0.90, "te90"), (0.50, "te50"), (0.10, "te10")):
        ax.axhline(lvl, ls=":", lw=0.8, color="0.6")
        ax.text(4, lvl + 0.015, lab, fontsize=8, color="0.45")
    now = next((r for r in rows if r["leg"] == head), None)
    if now:
        for key, lvl in (("te90_s", 0.90), ("te50_s", 0.50), ("te10_s", 0.10)):
            if now.get(key):
                ax.plot([now[key]], [lvl], "o", ms=6, color=COLORS[head], zorder=5)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("wood remaining / m0")
    ax.set_title("conversion   (te<p> = wood fallen to p% of m0)", fontsize=10)
    ax.set_xlim(0, 620)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)


def panel_inventory(ax, series, head):
    s = series[head]
    m0 = s["m0"]
    for key, lab, col in (("wood", "wood", "#8c564b"), ("char", "char", "#1a7f37"),
                          ("char1", "intermediate", "#4c72b0"),
                          ("tar", "tar", "#e377c2")):
        if s.get(key) is None:
            continue
        ax.plot(s["t"], s[key] / m0, lw=1.8, color=col, label=lab)
    ax2 = ax.twinx()
    ax2.plot(s.get("TS_center_t", s["t"]), s["TS_center"], lw=1.4, color="k",
             ls="--", label="TS center (K)")
    ax2.set_ylabel("TS center (K)", fontsize=9)
    ax2.tick_params(labelsize=8)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("solid inventory / m0")
    ax.set_title(f"{head} species budget   "
                 "(Park model-3: wood -> tar | char1 ; char1 -> 0.65 char + 0.35 gas)",
                 fontsize=9)
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right", framealpha=0.9)


def panel_thermometer(ax, rows, head):
    T = np.linspace(560.0, 700.0, 400)
    ax.plot(T, 1.0 / (1.0 + CMP.A1_OVER_A2 * np.exp(-CMP.DELTAR / T)), lw=1.6,
            color="0.35", label=r"$s=1/(1+(A_1/A_2)e^{-(E_1-E_2)/RT})$", zorder=1)
    park = next(r for r in rows if r["leg"] == "Park/exp")
    ax.plot([park["T_eff_K"]], [park["s"]], "*", ms=18, color=COLORS["Park/exp"],
            zorder=5, label="Park/exp")
    for r in rows:
        if r["leg"] == "Park/exp" or not r.get("T_eff_K"):
            continue
        ax.plot([r["T_eff_K"]], [r["s"]], "o", ms=7, color=COLORS.get(r["leg"], "k"),
                zorder=4, label=r["leg"])
    now = next((r for r in rows if r["leg"] == head), None)
    d = now["T_eff_K"] - park["T_eff_K"] if now else float("nan")
    ax.set_xlabel(r"production thermometer  $T_{eff}$  (K)")
    ax.set_ylabel(r"invariant  $s = char/0.65 + char1$")
    ax.set_title(f"char1-burnout completion: {head} sits {d:.0f} K above Park",
                 fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)


def panel_ab(ax, series, head):
    now, eq = series[head], series["LBM/eq15"]
    t = now["t"]
    for key, lab in (("wood", "wood"), ("char", "char"), ("char1", "intermediate")):
        if now.get(key) is None or eq.get(key) is None:
            continue
        # the archived leg sampled from t=0 (601 rows) and this one from t=2
        # (600 rows): resample the reference onto this leg's sample times rather
        # than truncating by index.
        ref = np.interp(t, eq["t"], eq[key])
        denom = np.where(np.abs(ref) > 1e-9 * now["m0"], ref, np.nan)
        ax.plot(t, 100.0 * (now[key] - ref) / denom, lw=1.3, label=lab)
    ts_t = now.get("TS_center_t", t)
    ts_ref = np.interp(ts_t, eq.get("TS_center_t", eq["t"]), eq["TS_center"])
    ax.plot(ts_t, now["TS_center"] - ts_ref, lw=1.3, ls="--", label="TS center (K)")
    ax.axhline(0.0, color="0.4", lw=0.9)
    ax.set_xlabel("t (s)")
    ax.set_ylabel(f"{head} - LBM/eq15   [%]")
    ax.set_title("code-neutrality vs the archived eq15 leg (same config; the diff "
                 "is Qoder Eq.15 emissivity + kernel fusion + plain removal)",
                 fontsize=8.5)
    ax.set_xlim(0, 1200)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="eq15post")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    head = f"LBM/{a.branch}"
    out = Path(a.out) if a.out else (ROOT / "data" / "benchmark" /
                                     "ax_macro_tga_legs" /
                                     f"h300_688_{a.branch}_2026-10-02" /
                                     "h300_688_bench.png")
    series, rows, t_match = load([a.branch])
    if head not in series:
        raise SystemExit(f"leg LBM/{a.branch} not found (no leg json + sampling dir)")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    panel_wood(axes[0, 0], series, rows, head)
    panel_inventory(axes[0, 1], series, head)
    panel_thermometer(axes[1, 0], rows, head)
    panel_ab(axes[1, 1], series, head)
    fig.suptitle("LBM_ax 688 K macro-TGA benchmark  (Park 25.4 mm sphere, 300 mm "
                 f"tube, strict Guo2009 AB+BGK, mode-20, t_match={t_match:.0f} s)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    for r in rows:
        print(f"{r['leg']:14s} te90={r.get('te90_s')} te50={r.get('te50_s')} "
              f"te10={r.get('te10_s')} char={r.get('char_final_extrap')} "
              f"s={r.get('s')} Teff={r.get('T_eff_K')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
