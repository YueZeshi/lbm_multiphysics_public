"""Conversion-curve verdict: X(t) for every scheme at every furnace level, against
the experiment's macro-TGA mass-loss record -- plus the residual curve that shows
WHERE the disagreement lives.

Role:
    The counterpart of `plot_exotherm_verdict.py` for the second half of the
    campaign's question.  `plot_exotherm_verdict.py` answers "does any scheme
    reproduce the exothermic peak?"; this answers "and does it get the pyrolysis
    itself right?" -- which the terminal-conversion tables cannot, because every
    scheme's terminal `X` agrees with the experiment to a few points while the
    mid-curve can be off by an order of magnitude more (measured: terminal
    agreement <= 0.05 at every level, mid-curve `rmseX` 0.047-0.125).

    Layout mirrors the temperature verdict plate so the two read as a pair: two
    columns per furnace level --
        col (a) = X(t), every scheme plus the experiment, wide and translucent
        col (b) = the SAME curves minus the experiment, on the experiment's own
                  time grid (the windows differ per level, so the overlap is the
                  only common ruler).  A curve that sits above zero converts too
                  fast; one that dives below converts too slowly.
    Colour identifies the scheme and is shared with the temperature plate.

    Every number printed or annotated comes from `ax_exp_feature_score`, which is
    the instrument of record for the conversion comparison, so the plate cannot
    disagree with the report's table.  Legs come from `tscan_data.scan_state`, so
    the same 98 %-of-endTime completeness rule applies and a partial leg is named
    rather than drawn.

Callers:
    Run from the repository root with the managed interpreter:

        .venv/Scripts/python.exe scripts/experiments/plot_conversion_verdict.py
        .venv/Scripts/python.exe scripts/experiments/plot_conversion_verdict.py --schemes m3,park5

    Writes `_viz_flow_attribution/sweep/conversion_verdict.png`.  ASCII output
    only (the native Windows console is GBK).  Exit 0 = a plate was written,
    1 = no level is complete in every requested scheme (nothing drawn).
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ax_exp_feature_score as fx  # noqa: E402
from tscan_data import OUT, ROOT, scan_state  # noqa: E402

ALL_SCHEMES = ("m3", "park5", "park6", "park6comsol")
STYLE = {
    "m3": dict(color="#6a6a6a", lw=1.8, ls="--",
               label="m3: model-3, three reactions"),
    "park5": dict(color="#CC6677", lw=1.8, ls="-.",
                  label="park5: model-1, five reactions"),
    "park6": dict(color="#332288", lw=2.6, ls="-",
                  label="park6: Table 10 proposed, six reactions"),
    "park6comsol": dict(color="#117733", lw=2.6, ls="-",
                        label="park6comsol: six reactions, reference parameters"),
}
EXP_COLOR = "#882255"
LW_EXP = 5.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schemes", default=",".join(ALL_SCHEMES),
                    help="comma list, in plot order (default: all four)")
    ap.add_argument("--levels", default="", help="comma list of furnace levels")
    a = ap.parse_args()
    schemes = [s.strip() for s in a.schemes.split(",") if s.strip()]
    bad = [s for s in schemes if s not in STYLE]
    if bad:
        print("unknown scheme(s): %s; known: %s" % (", ".join(bad), ", ".join(ALL_SCHEMES)))
        return 2

    st = {s: {int(r["T"]): r for r in scan_state(s)} for s in schemes}
    levels = sorted({T for s in schemes for T in st[s]})
    if a.levels:
        want = {int(x) for x in a.levels.split(",") if x.strip()}
        levels = [T for T in levels if T in want]

    print("  conversion-curve verdict: X(t) per scheme against the macro-TGA record")
    print("  %5s  " % "T" + "  ".join("%13s" % s for s in schemes))
    rows = []
    for T in levels:
        cells = []
        for s in schemes:
            r = st[s][T]
            cells.append("complete" if r["ok"] else
                         ("PARTIAL" if r["partial"] else "not started"))
        rows.append((T, cells))
        print("  %5.0f  " % T + "  ".join("%13s" % c for c in cells))

    drawn = [T for T, cells in rows if all(c == "complete" for c in cells)]
    for s in schemes:
        miss = [T for T in levels if not st[s][T]["ok"]]
        if miss:
            print("\n  %s: incomplete at " % s
                  + ", ".join("%.0f K" % T for T in miss)
                  + "  -- those levels are left out of the panels")
    if not drawn:
        print("\n[no panel drawn: no level is complete in every requested scheme]")
        return 1

    fig, axes = plt.subplots(len(drawn), 2, figsize=(13.4, 2.95 * len(drawn)))
    if len(drawn) == 1:
        axes = np.asarray([axes])

    for i, T in enumerate(drawn):
        a_x, a_d = axes[i]
        te, xe = fx.exp_massdrop(T)
        scores = {}
        for s in schemes:
            d = st[s][T]["d"]
            xm_t, xm = fx.lbm_conversion(d)
            if not xm_t:
                continue
            a_x.plot(xm_t, xm, zorder=3, **STYLE[s])
            pairs = [(fx.at(xm_t, xm, xq), y) for xq, y in zip(te, xe)]
            resid = [(x - y) for x, y in pairs if x is not None]
            rt = [xq for xq, x in zip(te, pairs) if x[0] is not None]
            if resid:
                a_d.plot(rt, resid, zorder=3, **STYLE[s])
            sc = fx.score(s, d, T, True)
            if sc:
                scores[s] = sc

        a_x.plot(te, xe, lw=LW_EXP, color=EXP_COLOR, alpha=.30, zorder=1,
                 label="Park experiment (macro-TGA mass loss)")
        a_x.set_ylim(-0.03, 1.05)
        a_x.set_title("(%s) T = %d K: conversion X(t)" % (chr(97 + i), T), fontsize=10.5)
        a_x.set_xlabel("time [s]", fontsize=9)
        a_x.set_ylabel("X = 1 - m/m0", fontsize=9)
        a_x.grid(alpha=.25, lw=.6)

        a_d.axhline(0.0, color=EXP_COLOR, lw=1.6, alpha=.55, zorder=1)
        a_d.set_title("(%s) T = %d K: X(scheme) - X(experiment)"
                      % (chr(97 + i + len(drawn)), T), fontsize=10.5)
        a_d.set_xlabel("time [s]", fontsize=9)
        a_d.set_ylabel("residual", fontsize=9)
        a_d.grid(alpha=.25, lw=.6)

        print()
        print("  ===== T = %d K " % T + "=" * 62)
        print("  %12s %8s %8s %10s %8s %8s"
              % ("scheme", "X@exp_end", "exp_X", "dX_same", "rmseX", "biasX"))
        if te and xe:
            print("  %12s %8.4f %8.4f %10s %8s %8s"
                  % ("EXPERIMENT", xe[-1], xe[-1], "0.0000", "-", "-"))
        for s in schemes:
            sc = scores.get(s)
            if not sc or sc["x_rmse"] is None:
                continue
            d_same = (sc["x_lbm_at_exp_end"] - sc["x_exp_end"]
                      if sc["x_lbm_at_exp_end"] is not None else float("nan"))
            print("  %12s %8s %8s %10.4f %8.4f %8.4f"
                  % (s,
                     "%8.4f" % sc["x_lbm_at_exp_end"] if sc["x_lbm_at_exp_end"] is not None else "     n/a",
                     "%8.4f" % sc["x_exp_end"] if sc["x_exp_end"] is not None else "     n/a",
                     d_same, sc["x_rmse"], sc["x_bias"]))

    handles = [plt.Line2D([], [], **STYLE[s]) for s in schemes if s in scores]
    handles.append(plt.Line2D([], [], lw=LW_EXP, color=EXP_COLOR, alpha=.45,
                              label="Park experiment"))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5),
               fontsize=9, frameon=False, bbox_to_anchor=(.5, -.008))
    fig.suptitle("Does the kinetics get the pyrolysis right?  Conversion against the "
                 "macro-TGA record", fontsize=12.5, y=.999)
    fig.text(.5, .986, "colour = scheme, wide translucent = Park experiment.  Left of "
             "each pair: X(t).  Right: the same curves minus the experiment, so the "
             "sign and the timing of the error are visible -- a terminal-X table "
             "shows neither.", ha="center", fontsize=9.4, color="0.3")
    fig.subplots_adjust(left=.075, right=.985, top=.955, bottom=.075,
                        hspace=.52, wspace=.20)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "conversion_verdict.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    print()
    print("[plot]", os.path.relpath(p, ROOT))

    print()
    print("  ===== verdict " + "=" * 66)
    for T in drawn:
        te, xe = fx.exp_massdrop(T)
        got = []
        for s in schemes:
            sc = fx.score(s, st[s][T]["d"], T, True)
            if sc and sc["x_rmse"] is not None:
                got.append((sc["x_rmse"], s, sc))
        if not got:
            continue
        got.sort()
        best = got[0]
        worst = got[-1]
        print("  T = %3d K: closest mass curve %s (rmseX %.3f, bias %+.3f); "
              "furthest %s (%.3f, %+.3f)"
              % (T, best[1], best[0], best[2]["x_bias"],
                 worst[1], worst[0], worst[2]["x_bias"]))
    print("  Every scheme's terminal X agrees with the experiment to a few points; "
          "the residual curves show the mid-run error that terminal agreement hides.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
