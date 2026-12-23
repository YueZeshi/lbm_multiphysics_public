#!/usr/bin/env python
"""Plot the 688 K Darcy-coefficient ladder on the darcy-high drag lane.

Two readings the benchmark needs and cannot get from a single leg:

  (a) conversion curves -- how much the drag lane and D_c move the timeline;
  (b) char yield / te10 vs D_c -- which shows whether the answer still DEPENDS on
      the coefficient.  It stops depending on it exactly when the pore
      convection is frozen (delta = 1/sqrt(eps*D_lu) << 1 cell), which is the
      regime Zuk's D_c = 6e10 m^-2 lives in.  A plateau there is the physical
      answer; a plateau is also what a broken lane would fake, so the panel is
      paired with the low-D_c control leg (same lane, same coefficient as the
      production family) that must land on the default lane's reading.

Every anchor comes from `ax_h300_of_compare.py`, so the figure and the table
cannot drift apart.

    .venv/Scripts/python.exe scripts/experiments/plot_ax_darcy_ladder.py
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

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

LEVEL = 688
# branch -> (darcy coefficient in m^-2, label); the first is the production
# family's own coefficient, run on the DEFAULT lane, as the control.
LADDER = [("eq15post", 2.5e6, "default lane, 2.5e6 (production)"),
          ("dh2p5e6", 2.5e6, "darcy-high, 2.5e6 (lane control)"),
          ("dh1e8", 1.0e8, "darcy-high, 1e8"),
          ("dh1e10", 1.0e10, "darcy-high, 1e10"),
          ("dh6e10", 6.0e10, "darcy-high, 6e10 (Zuk D_c)")]
COLORS = ["#c44e52", "#dd8452", "#4c72b0", "#55a868", "#1a7f37"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else (ROOT / "data" / "benchmark" /
                                     "ax_macro_tga_legs" /
                                     "h300_darcy_ladder_2026-10-02" /
                                     "darcy_ladder_688.png")
    rows, series = [], []
    for br, d, lab in LADDER:
        s = CMP.leg_series(f"h300T{LEVEL:g}{br}")
        if s is None:
            print(f"[missing] {br}")
            continue
        series.append((lab, s))
        rows.append((d, CMP.row_from(f"LBM/{br}", s["t"], s["wood"], s["char1"],
                                     s["char"], s["m0"], float(s["t"][-1]),
                                     s.get("TS_center"), outlet=s)))
    if not rows:
        raise SystemExit("no ladder legs found; run them first")
    of3d = CMP.of_series(LEVEL, "of3d")
    ofax = CMP.of_series(LEVEL, "ofax")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    ax = axes[0]
    for (lab, s), c in zip(series, COLORS):
        ax.plot(s["t"], s["wood"] / s["m0"], lw=1.6, color=c, label=lab)
    for o, c, lab in ((of3d, "#7f7f7f", "OF/of3d"), (ofax, "#b0b0b0", "OF/ofax")):
        if o is not None:
            ax.plot(o["t"], o["wood"] / o["m0"], lw=1.1, ls="--", color=c, label=lab)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("wood remaining / m0")
    ax.set_title("conversion", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.6, loc="upper right", framealpha=0.9)

    ax = axes[1]
    xs = [d for d, _ in rows]
    ax.plot(xs, [r["char_final_extrap"] for _, r in rows], "o-", color="#1a7f37",
            label="LBM char_end")
    if of3d is not None:
        t = float(min(float(of3d["t"][-1]), 1200.0))
        r = CMP.row_from("OF/of3d", of3d["t"], of3d["wood"], of3d["char1"],
                         of3d["char"], of3d["m0"], t)
        ax.axhline(r["char_final_extrap"], ls="--", lw=1.1, color="#7f7f7f",
                   label=f"OF/of3d {r['char_final_extrap']:.4f}")
    ax.axhline(CMP.PARK_CHAR_YIELD[LEVEL], ls=":", lw=1.3, color="#dd8452",
               label=f"Park/exp {CMP.PARK_CHAR_YIELD[LEVEL]:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("Darcy coefficient D_c (m$^{-2}$)")
    ax.set_ylabel("char yield  char + 0.65·char1")
    ax.set_title("char yield vs drag strength", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7, loc="center left", framealpha=0.9)

    ax = axes[2]
    ax.plot(xs, [r["te10_s"] for _, r in rows], "o-", color="#c44e52", label="te10")
    if of3d is not None:
        t = float(min(float(of3d["t"][-1]), 1200.0))
        r = CMP.row_from("OF/of3d", of3d["t"], of3d["wood"], of3d["char1"],
                         of3d["char"], of3d["m0"], t)
        ax.axhline(r["te10_s"], ls="--", lw=1.1, color="#7f7f7f",
                   label=f"OF/of3d {r['te10_s']:.0f}s")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Darcy coefficient D_c (m$^{-2}$)")
    ax.set_ylabel("te10 (s)")
    ax.set_title("90 % conversion time vs drag strength", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7, loc="upper left", framealpha=0.9)

    fig.suptitle(f"ax 688 K macro-TGA on the darcy-high lane — Darcy coefficient "
                 f"ladder ({LADDER[-1][2]})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    print(f"\n{'leg':<34}{'te90':>8s}{'te50':>8s}{'te10':>8s}{'char_end':>10s}"
          f"{'T_eff':>8s}{'TS_c_pk':>9s}{'expcl':>7s}")
    for (d, r), (br, _, lab) in zip(rows, LADDER):
        if r["leg"] not in [x["leg"] for x in [r]] and r.get("te10_s") is None:
            continue
        f = lambda v, s="{:.1f}": s.format(v) if v is not None else "--"  # noqa: E731
        print(f"{lab:<34}{f(r.get('te90_s')):>8s}{f(r.get('te50_s')):>8s}"
              f"{f(r.get('te10_s')):>8s}"
              f"{f(r.get('char_final_extrap'), '{:.4f}'):>10s}"
              f"{f(r.get('T_eff_K')):>8s}{f(r.get('TS_center_peak_K')):>9s}"
              f"{f(r.get('export_closure'), '{:.3f}'):>7s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
