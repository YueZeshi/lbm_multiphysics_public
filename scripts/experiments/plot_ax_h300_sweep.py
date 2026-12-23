#!/usr/bin/env python
"""Plot the six-level ax furnace sweep against OF and the Park experiment.

Panels
  (a) conversion curves, one small multiple per furnace level:
      wood remaining / m0 vs t, LBM vs of3d vs ofax
  (b) char yield vs furnace temperature, every leg family + Park points
  (c) the production thermometer  T_eff vs T_furnace  with both fits
      (§25.2's four-point set and the six-level set), because that slope is the
      family's real question: how much of the furnace swing the conversion
      front actually tracks
  (d) te10 vs furnace temperature, log y

All readings come from `ax_h300_of_compare.py` (te crossings delegated to the
OF anchors module, the char/char1 invariant, the T_eff inversion, one matched
instant per level) so the figure cannot drift from its table.

    .venv/Scripts/python.exe scripts/experiments/plot_ax_h300_sweep.py \\
        [--branch eq15post] [--out PATH]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_spec = importlib.util.spec_from_file_location(
    "_h300cmp", ROOT / "scripts" / "experiments" / "ax_h300_of_compare.py")
CMP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CMP)

COLORS = {"OF/of3d": "#7f7f7f", "OF/ofax": "#b0b0b0", "LBM/base": "#c44e52",
          "LBM/eq15": "#4c72b0", "Park/exp": "#dd8452", "LBM/178mm": "#8172b3"}
HEAD_COLOR = "#1a7f37"


def rows_by_leg(entries):
    out: dict[str, dict[int, dict]] = {}
    for ent in entries:
        for r in ent["rows"]:
            out.setdefault(r["leg"], {})[ent["level_K"]] = r
    return out


def panel_conversion(ax, level, series, head):
    for name in ("OF/of3d", "OF/ofax", head):
        s = series.get(name)
        if s is None:
            continue
        ax.plot(s["t"], s["wood"] / s["m0"], lw=1.8 if name == head else 1.1,
                color=HEAD_COLOR if name == head else COLORS.get(name, "k"),
                label=name.replace("LBM/", ""), zorder=3 if name == head else 2)
    ax.set_title(f"{level:g} K", fontsize=9)
    ax.set_xlim(0, 700)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7.5)


def panel_char(ax, by_leg, head):
    for leg in ("OF/of3d", "OF/ofax", "LBM/base", "LBM/eq15", head, "Park/exp"):
        pts = [(lvl, r.get("char_final_extrap")) for lvl, r in
               sorted(by_leg.get(leg, {}).items())
               if r.get("char_final_extrap") is not None]
        if not pts:
            continue
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        c = HEAD_COLOR if leg == head else COLORS.get(leg, "k")
        if leg == "Park/exp":
            ax.plot(x, y, "*", ms=15, color=c, ls="none", zorder=5)
        else:
            ax.plot(x, y, "o-", ms=4.5, lw=1.4, color=c,
                    label=leg.replace("LBM/", ""))
    ax.set_xlabel("furnace T (K)")
    ax.set_ylabel("char yield  char + 0.65·char1")
    ax.set_title("char yield vs furnace temperature", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.9)


def panel_thermometer(ax, by_leg, head):
    T = np.linspace(600.0, 720.0, 200)
    ax.plot(T, 1.0 / (1.0 + CMP.A1_OVER_A2 * np.exp(-CMP.DELTAR / T)), lw=1.2,
            color="0.7", zorder=1, label="branch-fraction law")
    for leg in ("OF/of3d", "LBM/eq15", head, "Park/exp"):
        pts = [(lvl, r["T_eff_K"]) for lvl, r in sorted(by_leg.get(leg, {}).items())
               if r.get("T_eff_K")]
        if not pts:
            continue
        x = np.array([p[0] for p in pts], dtype=float)
        y = np.array([p[1] for p in pts], dtype=float)
        c = HEAD_COLOR if leg == head else COLORS.get(leg, "k")
        mk = "*" if leg == "Park/exp" else "o"
        ax.plot(x, y, mk, ms=13 if leg == "Park/exp" else 5.5, color=c, ls="none",
                zorder=5, label=leg.replace("LBM/", ""))
        # §25.2 quotes a four-point fit (688/736/783/879); the six-point set is
        # printed too because T_eff(T_furnace) is not linear
        m4 = CMP.fit_slope([(a, b) for a, b in zip(x, y) if a in CMP.POINTS_25])
        m6 = CMP.fit_slope(list(zip(x, y)))
        for f, style in ((m4, "--"), (m6, ":")):
            if f and f["n"] >= 3:
                xs = np.linspace(x.min(), x.max(), 10)
                ax.plot(xs, f["slope_K_per_K"] * xs + f["intercept_K"], ls=style,
                        lw=1.0, color=c, alpha=0.75,
                        label=f"{leg.replace('LBM/', '')} {f['n']}pt "
                              f"k={f['slope_K_per_K']:.3f}")
    ax.set_xlabel("furnace T (K)")
    ax.set_ylabel(r"$T_{eff}$ (K)")
    ax.set_title("production thermometer: dashed = 4-point (688..879), "
                 "dotted = all levels", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.2, loc="upper left", framealpha=0.9)


def panel_te(ax, by_leg, head):
    for leg in ("OF/of3d", "OF/ofax", "LBM/base", "LBM/eq15", head):
        pts = [(lvl, r["te10_s"]) for lvl, r in sorted(by_leg.get(leg, {}).items())
               if r.get("te10_s")]
        if not pts:
            continue
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        c = HEAD_COLOR if leg == head else COLORS.get(leg, "k")
        ax.plot(x, y, "o-", ms=4.5, lw=1.4, color=c, label=leg.replace("LBM/", ""))
    ax.set_yscale("log")
    ax.set_xlabel("furnace T (K)")
    ax.set_ylabel("te10 (s)")
    ax.set_title("time to 90 % conversion", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="eq15post")
    ap.add_argument("--levels", type=int, nargs="*", default=list(CMP.LEVELS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    head = f"LBM/{a.branch}"
    out = Path(a.out) if a.out else (ROOT / "data" / "benchmark" /
                                     "ax_macro_tga_legs" /
                                     f"h300_sweep_{a.branch}_2026-10-02" /
                                     "h300_sweep_bench.png")
    # a variant sweep is only readable against the legs it replaces, so every
    # known branch for these levels goes into one figure
    branches = list(dict.fromkeys(["base", "eq15", "eq15post", a.branch]))
    entries = CMP.build_levels(a.levels, branches)
    have = [e for e in entries if e["rows"] and CMP.leg_series(
        f"h300T{e['level_K']:g}{a.branch}")]
    if not have:
        raise SystemExit(f"no leg series for branch {a.branch!r}; run "
                         f"ax_h300_temp_sweep.py --branches {a.branch} first")
    by_leg = rows_by_leg(entries)
    series = {}
    for e in entries:
        for name, src in (("OF/of3d", "of3d"), ("OF/ofax", "ofax")):
            if name not in series:
                s = CMP.of_series(e["level_K"], src)
                if s is not None:
                    series[name] = s
        for br in branches:
            s = CMP.leg_series(f"h300T{e['level_K']:g}{br}")
            if s is not None:
                series.setdefault(f"LBM/{br}", s)

    fig = plt.figure(figsize=(14.0, 12.4))
    gs = fig.add_gridspec(3, 3, hspace=0.34, wspace=0.26)
    for k, ent in enumerate(have):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        panel_conversion(ax, ent["level_K"], series, head)
        if k % 3 == 0:
            ax.set_ylabel("wood remaining / m0")
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
        if k // 3 == 1:
            ax.set_xlabel("t (s)")
    panel_char(fig.add_subplot(gs[2, 0]), by_leg, head)
    panel_thermometer(fig.add_subplot(gs[2, 1]), by_leg, head)
    panel_te(fig.add_subplot(gs[2, 2]), by_leg, head)
    fig.suptitle("ax h300 furnace sweep vs OF + Park experiment "
                 f"(LBM/{a.branch}, green)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")

    print(f"\n{'level':>7s} {'leg':>12s} {'te90':>8s} {'te50':>8s} {'te10':>8s} "
          f"{'char_end':>9s} {'T_eff':>8s} {'expcl':>7s}")
    for ent in entries:
        for r in ent["rows"]:
            if r["leg"] not in ("OF/of3d", "OF/ofax", head, "Park/exp"):
                continue
            fmt = lambda v, f="{:.1f}": f.format(v) if v is not None else "--"  # noqa: E731
            print(f"{ent['level_K']:7g} {r['leg']:>12s} "
                  f"{fmt(r.get('te90_s')):>8s} {fmt(r.get('te50_s')):>8s} "
                  f"{fmt(r.get('te10_s')):>8s} "
                  f"{fmt(r.get('char_final_extrap'), '{:.4f}'):>9s} "
                  f"{fmt(r.get('T_eff_K')):>8s} "
                  f"{fmt(r.get('export_closure'), '{:.3f}'):>7s}")
    for leg in ("OF/of3d", "LBM/eq15", head, "Park/exp"):
        pts = sorted((l, r["T_eff_K"]) for l, r in by_leg.get(leg, {}).items()
                     if r.get("T_eff_K"))
        for name, sel in (("4pt", CMP.POINTS_25), ("6pt", None)):
            sub = [(l, v) for l, v in pts if sel is None or l in sel]
            f = CMP.fit_slope(sub)
            if f:
                print(f"  {leg:12s} {name} slope={f['slope_K_per_K']:.4f} "
                      f"int={f['intercept_K']:.1f} n={f['n']} "
                      f"resid<={f['max_abs_resid_K']}K")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
