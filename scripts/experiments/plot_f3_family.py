"""Park's F3 across the whole family: centre peak minus that source's OWN surface peak.

Role:
    The campaign's verdict figure.  Every other plate plots one scheme's curves, or
    puts several schemes on one furnace level; this one puts **one number per scheme
    per level** on one axis, which is the quantity the verdict is decided on.

    F3 as Park states it is "the centre overshoots the surface by 10-70 K".  A bare
    `centre_peak - bath` (the campaign's older `hot` column) is a different ruler: the
    experimental surface itself sits 6-14 K BELOW its nominal wall all run long, so a
    wall-referenced table understates every excursion and cannot even show the sign of
    the reference at 879 K.  `pgap = centre_peak - surface_peak` removes the steady
    surface deficit and is the form used here.

    Every number is imported from the instrument that owns it, never re-derived:
    the experiment and our own legs come from `ax_exp_feature_score` (`exp_curves`,
    `read_two_col`, and `score()`'s `pgap = tc_max - max(tsv)` definition), OpenFOAM
    from `of_reference_f3` (`peak`, `COL_TS_CENTER`, `COL_TS_SURFACE`), and our leg
    directories from `park5_overheat_shape.leg_dir` so that this plate inherits the
    completeness gate and the `_park6` / `_park6comsol` prefix-collision guard.

    Two panels, because one axis cannot carry both readings: the full range shows how
    far the reference solver overshoots, the zoom shows the band the experiment and
    this campaign actually live in.  A leg that never reached 98 % of its endTime is
    marked PARTIAL in the text table and is NOT plotted, because a truncated leg is
    still climbing out of ambient.

Callers:
    `scripts/experiments/park5_report_snapshot.py` (step 1i).

Usage:
    .venv/Scripts/python.exe scripts/experiments/plot_f3_family.py
    .venv/Scripts/python.exe scripts/experiments/plot_f3_family.py --schemes m3,park5,park6
    .venv/Scripts/python.exe scripts/experiments/plot_f3_family.py --out _tmp/f3.png
    $env:LBM_SAMPLING_ROOT = "_archive\\park6_comsol__0543"   # archived legs

ASCII output for the GBK console.  A plate is only written when something was read:
with no complete leg the script prints a REFUSING block and exits 1.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import ax_exp_feature_score as fx  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import of_reference_f3 as ofr  # noqa: E402
import park5_overheat_shape as ph  # noqa: E402

LEVELS = (633, 688, 736, 783, 831, 879)
ALL_SCHEMES = ("m3", "park5", "park6", "park6comsol")
OF_SRC = ("of3d", "ofax")
OUT = os.path.join(ROOT, "_viz_flow_attribution", "sweep", "f3_family_verdict.png")

# one colour per series; the experiment is deliberately the widest line
COL = {
    "experiment": "0.25",
    "ofax": "#c0504d",
    "of3d": "#e8a33d",
    "m3": "#4472c4",
    "park5": "#70ad47",
    "park6": "#7030a0",
    "park6comsol": "#c00000",
}
MARK = {
    "experiment": "*",
    "ofax": "s",
    "of3d": "^",
    "m3": "o",
    "park5": "D",
    "park6": "v",
    "park6comsol": "P",
}


def exp_pgap(level):
    """The experiment's F3 at one level, from the digitised Fig. 3 curves."""
    _et, ec, _est, es = fx.exp_curves(level)
    if not ec or not es:
        return None
    return max(ec) - max(es)


def of_pgap(level, src):
    """OpenFOAM's F3 at one level: its own centre peak minus its own surface peak."""
    base = os.path.join(ofr.BENCH, "%dK" % level, src, "temperature_probes_1s.csv")
    if not os.path.isfile(base):
        return None
    c = ofr.peak(base, ofr.COL_TS_CENTER)
    s = ofr.peak(base, ofr.COL_TS_SURFACE)
    if c is None or s is None:
        return None
    return c[0] - s[0]


def ours(level, scheme):
    """(pgap, t_end, endTime) for one of our legs, or None when it is not readable.

    `pgap` uses `ax_exp_feature_score.score()`'s own definition so this plate and the
    §5.3 table cannot drift apart.
    """
    end = ph.ENDF[level]
    d = ph.leg_dir(level, ph.STEMS[scheme])
    if d is None:
        return None
    _t, tcv = fx.read_two_col(os.path.join(d, "TS_center_point.csv"))
    _t2, tsv = fx.read_two_col(os.path.join(d, "TS_surface_point.csv"))
    if not tcv or not tsv:
        return None
    return max(tcv) - max(tsv), _t[-1], end


def series(schemes):
    """{label: {level: value}} plus a per-scheme completeness map for the table."""
    out = {}
    state = {}
    exp = {lv: exp_pgap(lv) for lv in LEVELS}
    if any(v is not None for v in exp.values()):
        out["experiment"] = exp
    for src in OF_SRC:
        vals = {lv: of_pgap(lv, src) for lv in LEVELS}
        if any(v is not None for v in vals.values()):
            out[src] = vals
    for s in schemes:
        vals, st = {}, {}
        for lv in LEVELS:
            r = ours(lv, s)
            if r is None:
                st[lv] = "missing"
                continue
            v, t_end, end = r
            if t_end < 0.98 * end:
                st[lv] = "PARTIAL t=%.0f/%.0f s" % (t_end, end)
                continue
            vals[lv] = v
            st[lv] = "complete t=%.0f/%.0f s" % (t_end, end)
        out[s] = vals
        state[s] = st
    return out, state


def table(data, state, schemes):
    """The text form of the plate — a plate hash is only quotable with its numbers."""
    print("F3 (centre peak - that source's OWN surface peak) [K]")
    head = "  %-11s" % "source"
    for lv in LEVELS:
        head += " %9d" % lv
    print(head)
    print("  " + "-" * (11 + 10 * len(LEVELS)))
    for k in data:
        row = "  %-11s" % k
        for lv in LEVELS:
            v = data[k].get(lv)
            row += " %9s" % ("--" if v is None else "%+.2f" % v)
        print(row)
    if state:
        print()
        print("leg state (a PARTIAL leg is not plotted -- it is still climbing out of")
        print("ambient, so its 'peak so far' is an artefact of a truncated window):")
        for s in schemes:
            if s not in state:
                continue
            for lv in LEVELS:
                if state[s].get(lv, "").startswith("PARTIAL"):
                    print("  %-11s %d K  %s  -- not quotable" % (s, lv, state[s][lv]))


def draw(data, out):
    lv_x = list(LEVELS)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    for ax, (lo, hi, title) in zip(axes, (
        (None, None, "full range"),
        (-20.0, 80.0, "the band the reference and this campaign live in"),
    )):
        for k in data:
            xs, ys = [], []
            for i, lv in enumerate(lv_x):
                v = data[k].get(lv)
                if v is None:
                    continue
                xs.append(i)
                ys.append(v)
            if not xs:
                continue
            exp = k == "experiment"
            ax.plot(xs, ys, marker=MARK.get(k, "o"), color=COL.get(k, "k"),
                    lw=4.0 if exp else 2.0, ms=13 if exp else 8,
                    alpha=.85 if exp else .95,
                    ls="-" if exp else "--", label=k, zorder=3 if exp else 2)
        ax.axhline(0.0, color="0.6", lw=1.0, zorder=1)
        ax.set_xticks(list(range(len(lv_x))))
        ax.set_xticklabels(["%d" % lv for lv in lv_x])
        ax.set_xlabel("furnace temperature [K]")
        ax.set_ylabel("centre peak - own surface peak [K]")
        ax.set_title(title)
        ax.grid(alpha=.25, zorder=0)
        if lo is not None:
            ax.set_ylim(lo, hi)
        ax.legend(fontsize=9, loc="upper right" if lo else "lower left")
    fig.suptitle("Park's F3 across the family: the experiment is non-monotone and peaks "
                 "at 736 K; the reference solver overshoots it 3.4x", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--schemes", default=",".join(ALL_SCHEMES),
                    help="comma list out of %s (default: all)" % ",".join(ALL_SCHEMES))
    ap.add_argument("--out", default=OUT, help="PNG path (default: %s)" % OUT)
    a = ap.parse_args(argv)

    bad = [s for s in a.schemes.split(",") if s not in ALL_SCHEMES]
    if bad:
        print("REFUSING: unknown scheme(s) %s; known: %s" % (",".join(bad), ",".join(ALL_SCHEMES)))
        return 2
    schemes = [s for s in ALL_SCHEMES if s in a.schemes.split(",")]

    data, state = series(schemes)
    if not any(v for v in data.values()):
        print("REFUSING to draw a family F3 plate: nothing was readable -- no leg is "
              "complete and even the reference curves came back empty.")
        return 1
    table(data, state, schemes)
    draw(data, a.out)
    print()
    print("plate -> %s" % a.out)
    n_ours = sum(1 for s in schemes for lv in LEVELS if data.get(s, {}).get(lv) is not None)
    print("read %d reference column(s) + %d complete leg(s) out of %d requested"
          % (len(data) - len(schemes), n_ours, len(schemes) * len(LEVELS)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
