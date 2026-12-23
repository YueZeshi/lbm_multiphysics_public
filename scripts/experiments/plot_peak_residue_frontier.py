"""The peak-vs-residue frontier: can one parameterisation do both at once?

Role:
    The campaign's capstone figure.  Every other plate answers "how big is the
    centre excursion" (``plot_f3_family.py``) or "how far is the mass curve"
    (``plot_conversion_verdict.py``); this one puts the two on **one scatter** so
    the trade-off is visible: x is the excursion amplitude, y is how much residue
    we left compared with the experiment.

Callers:
    ``scripts/experiments/plot_peak_residue_frontier.py`` (CLI).

Reading convention (both axes are imported, never re-derived here):
    x = ``pgap`` = centre PEAK minus that source's OWN surface PEAK -- Park's own
        statement of F3 ("centre overshoots the surface by 10-70 K").  The
        campaign's older ``hot = centre peak - bath`` understates every excursion
        because the experimental surface sits 6-14 K below its nominal wall all
        run long, so it is not used here.
    y = terminal residue ratio ``(1 - X_ours) / (1 - X_exp)``, each side evaluated
        at **its own** run end.  That is the definition section 7.5 of the report
        quotes (the reference-parameter leg reads 0.4174 / 0.211 = 1.98x).  It
        mixes a window difference by construction -- the experiment's macro-TGA
        record ends earlier than ours at 633/688/783/831/879 K -- so the
        same-window companion metric is ``rmseX`` in the report's section 5.4 and
        is printed alongside.

    The experiment's own ideal point is therefore ``(exp_pgap, 1.0)`` for each
    level: a scheme that reproduced both would sit on the horizontal line y = 1
    at that level's vertical line.

Every number comes from ``ax_exp_feature_score.score()`` (the instrument that owns
``pgap``, ``x_lbm_end`` and ``x_exp_end``) and the leg directories come from
``tscan_data.scan_state()``, which applies the repository's >= 98 %-of-endTime
completeness rule; a short leg is marked PARTIAL and is never plotted.

The archived reference-parameter leg lives outside the sampling root
under the name ``sampling_ofcp_T736_park6`` (it predates the stem split), so it is
added explicitly with ``--extra park6comsol:736:<dir>`` rather than by pointing
``LBM_SAMPLING_ROOT`` at the archive -- reading it as ``--scheme park6`` would
apply Table 10's pool enthalpy to a reference-parameter leg (the R2 error class
recorded in the report's section 9.3).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.path.join(str(ROOT), "scripts", "experiments"))

import ax_exp_feature_score as fx  # noqa: E402
from tscan_data import scan_state  # noqa: E402

LEVELS = (633, 688, 736, 783, 831, 879)
ALL_SCHEMES = ("m3", "park5", "park6", "park6comsol")
STYLE = {
    "m3": ("o", "#1f77b4"),
    "park5": ("s", "#2ca02c"),
    "park6": ("^", "#d62728"),
    "park6comsol": ("D", "#9467bd"),
}
OUT = ROOT / "_viz_flow_attribution" / "sweep" / "peak_residue_frontier.png"


def residue_ratio(row):
    """Our terminal residue over the experiment's, each at its own run end."""
    if row["x_lbm_end"] is None or row["x_exp_end"] is None:
        return None
    if row["x_exp_end"] >= 1.0:
        return None
    return (1.0 - row["x_lbm_end"]) / (1.0 - row["x_exp_end"])


def collect(schemes, extra):
    """[(scheme, level, pgap, exp_pgap, ratio, rmseX, state)] for every leg found."""
    rows = []
    for scheme in schemes:
        have = {int(r["T"]): r for r in scan_state(scheme)}
        for level in LEVELS:
            rec = have.get(level)
            if rec is None or not rec.get("d"):
                continue
            if not rec["ok"]:
                print("  %-11s %4d  PARTIAL (t=%s/%.0f s) -- not quotable"
                      % (scheme, level, rec["t_end"], rec["end"]))
                continue
            row = fx.score("ofcp_T%d_%s" % (level, scheme), rec["d"], level, True)
            if row is None:
                print("  %-11s %4d  unreadable -- skipped" % (scheme, level))
                continue
            rows.append((scheme, level, row["pgap"], row["exp_pgap"],
                         residue_ratio(row), row["x_rmse"], "complete"))
    for spec in extra:
        scheme, _, rest = spec.partition(":")
        level, _, path = rest.partition(":")
        d = Path(path)
        if not d.is_dir():
            print("  --extra %s: directory not found -- skipped" % spec)
            continue
        row = fx.score("ofcp_T%s_%s" % (level, scheme), str(d), int(level), True)
        if row is None:
            print("  --extra %s: unreadable -- skipped" % spec)
            continue
        rows.append((scheme, int(level), row["pgap"], row["exp_pgap"],
                     residue_ratio(row), row["x_rmse"], "archived"))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Peak amplitude against terminal residue, one point per "
                    "scheme and furnace level (Park's own F3 ruler).")
    ap.add_argument("--schemes", default=",".join(ALL_SCHEMES),
                    help="comma list of schemes, default all four")
    ap.add_argument("--extra", action="append", default=[], metavar="SCHEME:LEVEL:DIR",
                    help="add a leg from outside the sampling root (repeatable)")
    ap.add_argument("--out", default=str(OUT), help="PNG path")
    a = ap.parse_args()

    schemes = [s.strip() for s in a.schemes.split(",") if s.strip()]
    bad = [s for s in schemes if s not in ALL_SCHEMES]
    if bad:
        print("unknown scheme(s): %s -- known: %s" % (", ".join(bad), ", ".join(ALL_SCHEMES)))
        return 2

    rows = collect(schemes, a.extra)
    if not rows:
        print("REFUSING to draw the frontier plate: no complete leg was readable.")
        print("VERDICT: NO TEETH -- nothing to plot.")
        return 1

    print()
    print("scheme       T[K]   pgap[K]  exp_pgap[K]  ratio(exp=1)  rmseX   note")
    for scheme, level, pgap, ep, ratio, rx, note in rows:
        print("  %-11s %4d  %+8.2f  %+10.2f  %12s  %6s  %s"
              % (scheme, level, pgap, ep,
                 "%.2fx" % ratio if ratio is not None else "n/a",
                 "%.3f" % rx if rx is not None else "n/a", note))
    print()
    print("rows: %d point(s) over %d scheme(s)" % (len(rows), len({r[0] for r in rows})))

    fig, ax = plt.subplots(figsize=(9.2, 7.0), dpi=110)
    ax.axhline(1.0, color="0.45", lw=1.2, ls="--", zorder=1)
    # The y-range must reach the reference-parameter outlier (1.98x) or the one
    # point this figure exists to show is clipped off the top -- the first
    # revision autoscaled to the 0.77-1.06 cluster and hid it.
    ax.set_ylim(0.70, 2.10)
    ax.annotate("experiment's residue", xy=(0.62, 1.0),
                xycoords=("axes fraction", "data"), color="0.35", fontsize=8,
                va="bottom")

    # the experiment's own target per level: (exp_pgap, 1.0), labelled once
    targets = {}
    for _scheme, level, _p, ep, _r, _rx, _n in rows:
        if ep is not None:
            targets[level] = ep
    for level in sorted(targets):
        ax.plot([targets[level]], [1.0], marker="*", ms=15, mfc="none",
                mec="0.25", mew=1.3, zorder=2)
        ax.annotate("%d K" % level, (targets[level], 1.0),
                    textcoords="offset points", xytext=(0, -16), ha="center",
                    fontsize=8, color="0.25")

    # Iterate over the schemes PRESENT in the rows, not over the --schemes
    # argument: the first revision looped over the latter, so an --extra row was
    # printed in the table and silently left off the figure.  The count check at
    # the end is what makes that impossible to repeat.
    plotted = 0
    for scheme in [s for s in ALL_SCHEMES if any(r[0] == s for r in rows)]:
        pts = [r for r in rows if r[0] == scheme]
        if not pts:
            continue
        marker, colour = STYLE[scheme]
        ax.plot([p[2] for p in pts], [p[4] for p in pts], ls="none", marker=marker,
                ms=8, mfc=colour, mec="white", mew=0.8, label=scheme, zorder=3)
        plotted += len(pts)
        for _s, level, pgap, _ep, ratio, _rx, _n in pts:
            if ratio is None:
                continue
            ax.annotate(str(level), (pgap, ratio), textcoords="offset points",
                        xytext=(6, 4), fontsize=7.5, color=colour)

    ax.set_xlabel("peak amplitude  pgap = centre peak - own surface peak  [K]")
    ax.set_ylabel("terminal residue / experiment's residue   (1.0 = matched)")
    ax.set_title("Park 2010 pyrolysis: centre excursion against residue left\n"
                 "stars = the experiment's own (peak, matched-residue) target per level",
                 fontsize=11)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("plotted %d of %d row(s) -- the two must agree" % (plotted, len(rows)))
    if plotted != len(rows):
        print("VERDICT: NO TEETH -- rows were read but not drawn; plate not trustworthy.")
        return 1
    print("plate -> %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
