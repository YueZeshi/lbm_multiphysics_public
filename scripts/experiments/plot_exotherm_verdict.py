"""The exothermic-peak verdict: centre temperature at every furnace level, for every
scheme in this campaign, against the experiment.

This is the plate the park6 question is decided on ("can the six-reaction kinetics
reproduce the experimental exothermic peak?").  The repository already carries
per-scheme family plates (`plot_tscan_family.py --scheme ...`, which answer "what does
this scheme look like") and the park5-vs-m3 plate (`plot_park5_vs_m3.py`, which answers
"what moved between those two").  Neither puts MORE THAN TWO kinetics schemes on one
axis, which is what a four-scheme verdict needs:

    rows     = furnace level (633 ... 879 K)
    col (a)  = centre temperature, ZOOMED on the LBM curves (the shapes)
    col (b)  = centre temperature, FULL range including the experiment (the amplitudes)
    colour   = scheme
    wide translucent curve = Park experiment

The two-column split follows the idiom already used on the family plate's overshoot
panel: a zoomed view is the only way to see whether a small excursion really peaks and
decays, and a full-range view is the only way to see how far short of the experiment it
still is.  Showing only the zoom would let a +12 K excursion look like a reproduction
of a +58.57 K one.

Every panel also prints the decisive scalars, and stdout carries them as a table:
dT_max = max(TS_centre) - T_bath, t_max = when, fallback = dT_max - dT(t_end) (how far
the centre comes back DOWN afterwards).  `fallback < 0.05 K` means the curve never
decays, so its maximum is a monotone approach to the bath rather than a thermal
excursion -- the distinction the whole question turns on.

A scheme whose leg is not COMPLETE is left off every panel and named on stdout (the
same completeness gate as `tscan_data.leg_status`), so a partial leg cannot enter as a
half curve.  ASCII-only prints.

    .venv/Scripts/python.exe scripts/experiments/plot_exotherm_verdict.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tscan_data import OUT, ROOT, exp_centre, ours, scan_state  # noqa: E402

# Canonical scheme order: oldest first, so the two six-reaction newcomers -- the ones
# this plate exists to judge -- are the last two legend entries.  main() narrows this
# from --schemes, which is how the plotting path is exercised before the later schemes
# have run.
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
LW_EXP = 5.0
FALLBACK_FLOOR = 0.05     # K; below this the "peak" is a monotone approach


def excursion(t, v, T):
    """(dT_max, t_max, fallback) for one centre-temperature series."""
    if t is None or v is None or len(t) == 0:
        return float("nan"), float("nan"), float("nan")
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    k = int(np.nanargmax(v))
    return float(v[k] - T), float(t[k]), float(v[k] - v[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--schemes", default=",".join(ALL_SCHEMES),
                    help="comma-separated subset of: " + ", ".join(ALL_SCHEMES)
                         + " (default: all)")
    a = ap.parse_args()
    SCHEMES = tuple(x.strip() for x in a.schemes.split(",") if x.strip())
    if not SCHEMES:
        ap.error("--schemes may not be empty")
    bad = [s for s in SCHEMES if s not in STYLE]
    if bad:
        ap.error(f"unknown scheme(s) {bad}; have {sorted(STYLE)}")

    st = {s: {r["T"]: r for r in scan_state(s)} for s in SCHEMES}
    # Union of the requested schemes' levels: taking the level list from a fixed
    # scheme name (this used to read `st["m3"]`) breaks the moment --schemes
    # excludes that name.
    levels = sorted({T for s in SCHEMES for T in st[s]})

    print("  exothermic-peak verdict: centre temperature per scheme")
    print(f"  {'T':>5s}  " + "  ".join(f"{s:>13s}" for s in SCHEMES))
    rows = []
    for T in levels:
        cells = []
        for s in SCHEMES:
            r = st[s][T]
            cells.append("complete" if r["ok"] else
                         ("PARTIAL" if r["partial"] else "not started"))
        rows.append((T, cells))
        print(f"  {T:5.0f}  " + "  ".join(f"{c:>13s}" for c in cells))

    # A level is drawn when every scheme is complete: a missing curve would change the
    # panel's ylim and silently restyle the comparison.
    drawn = [T for T, cells in rows if all(c == "complete" for c in cells)]
    missing = {s: [T for T in levels if not st[s][T]["ok"]] for s in SCHEMES}
    for s, Ts in missing.items():
        if Ts:
            print(f"\n  {s}: incomplete at " + ", ".join(f"{T:.0f} K" for T in Ts)
                  + "  -- those levels are left out of the panels")
    if not drawn:
        print("\n[no panel drawn: no level is complete in all schemes yet]")
        return 1

    fig, axes = plt.subplots(len(drawn), 2, figsize=(13.4, 2.95 * len(drawn)))
    if len(drawn) == 1:
        axes = np.asarray([axes])
    tmax = max(st[s][T]["end"] for s in SCHEMES for T in levels)
    table = []

    for i, T in enumerate(drawn):
        a_z, a_f = axes[i]
        curves, exps = [], []
        for s in SCHEMES:
            r = st[s][T]
            t, v = ours(r["d"], "TS_center_point", r["run"])
            if t is None:
                continue
            stl = dict(STYLE[s])
            lab = stl.pop("label")
            curves.append((s, np.asarray(t, float), np.asarray(v, float), stl, lab))
            exps.append(v)
        te, ec = exp_centre(T)

        for a in (a_z, a_f):
            a.axhline(T, color="0.62", lw=1.0, zorder=0)
            for _s, t, v, stl, _lab in curves:
                a.plot(t, v, zorder=4, **stl)
            a.set_xlim(0, tmax)
            a.grid(alpha=.3)
            a.set_ylabel(f"{T} K\ncentre [K]", fontsize=9)

        # zoomed: the LBM curves only, so their shapes are readable
        lo = min(float(np.nanmin(v)) for _s, _t, v, _sl, _l in curves)
        hi = max(float(np.nanmax(v)) for _s, _t, v, _sl, _l in curves)
        a_z.set_ylim(lo - 2.0, hi + 4.0)
        a_z.set_title(f"({chr(97 + i)}) T = {T} K: LBM schemes, zoomed", fontsize=10.5,
                      weight="bold", loc="left")

        # full: add the experiment, so the amplitude gap is not hidden
        if te is not None and ec is not None:
            a_f.plot(te, ec, lw=LW_EXP, color="#882255", alpha=.28, zorder=1)
            ke = int(np.nanargmax(ec))
            a_f.annotate(f"exp peak {float(ec[ke]) - T:+.1f} K", (te[ke], ec[ke]),
                         textcoords="offset points", xytext=(6, -2), fontsize=8.8,
                         weight="bold", color="#882255")
            hi = max(hi, float(np.nanmax(ec)))
        a_f.set_ylim(T - 30.0, hi + 12.0)
        who = "+".join(s for s, _t, _v, _sl, _l in curves)
        a_f.set_title(f"({chr(97 + i + len(drawn))}) T = {T} K: with experiment "
                      f"({who})", fontsize=10.5, weight="bold", loc="left")

        if i == len(drawn) - 1:
            a_z.set_xlabel("t [s]")
            a_f.set_xlabel("t [s]")
        if i == 0:
            for a in (a_z, a_f):
                for _s, _t, _v, stl, lab in curves:
                    a.plot([], [], zorder=4, **stl, label=lab)
                a.plot([], [], lw=LW_EXP, color="#882255", alpha=.45,
                       label="Park experiment")
            a_z.legend(fontsize=8.2, loc="lower right")
            a_f.legend(fontsize=8.2, loc="upper left")

        # the decisive scalars, per level and scheme
        print()
        print(f"  ===== T = {T} K " + "=" * 62)
        print(f"  {'scheme':>12s} {'dT_max[K]':>10s} {'t_max[s]':>9s} "
              f"{'fallback[K]':>12s} {'shape':>26s}")
        if te is not None and ec is not None:
            d, tm, fb = excursion(te, ec, T)
            print(f"  {'EXPERIMENT':>12s} {d:>10.2f} {tm:>9.1f} {fb:>12.2f} "
                  f"{'reference':>26s}")
            table.append((T, "exp", d, tm, fb))
        for s, t, v, _stl, _lab in curves:
            d, tm, fb = excursion(t, v, T)
            shape = ("RISES, PEAKS, DECAYS" if fb >= FALLBACK_FLOOR
                     else ("monotone (no excursion)" if d >= 0 else "never above bath"))
            print(f"  {s:>12s} {d:>10.2f} {tm:>9.1f} {fb:>12.2f} {shape:>26s}")
            table.append((T, s, d, tm, fb))

    fig.suptitle("Does the six-reaction kinetics reproduce the experimental exothermic "
                 "peak?  Centre temperature, every scheme, every furnace level",
                 fontsize=14.0, y=.998)
    fig.text(.5, .985, "colour = scheme, wide translucent = Park experiment.  Left of "
             "each row is zoomed on the LBM curves (shape); right includes the "
             "experiment (amplitude).  A maximum with fallback < "
             f"{FALLBACK_FLOOR} K never decays -- it is a monotone approach, not an "
             "excursion.", ha="center", fontsize=9.4, color="0.3")
    fig.subplots_adjust(left=.075, right=.985, top=.978, bottom=.035, hspace=.52,
                        wspace=.20)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "exotherm_peak_verdict.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    print()
    print("[plot]", p.relative_to(ROOT))

    # The one-line answer, computed rather than asserted.
    #
    # IMPORTANT: the panels above are restricted to `drawn` (levels complete in EVERY
    # scheme), but this verdict must NOT inherit that restriction.  Doing so drops a
    # peak that a scheme really does have at a level a sibling has not reached -- and
    # the drop is silent.  Measured 01:11, with the Table 10 633 K leg still
    # running: the restricted verdict printed "m3: peaks at 688 K", losing m3's 633 K
    # excursion (+6.03 K, fallback 2.32 K) purely because park6 had not got there.
    # So every scheme is classified over its OWN complete legs, by the same instrument
    # the report quotes, and the levels left out of the panels are named explicitly.
    import park6_verdict_table as vt
    print()
    print("  ===== verdict " + "=" * 66)
    exp_peaks = {}
    for T in levels:
        te, ec = exp_centre(T)
        if te is not None and ec is not None:
            exp_peaks[T] = excursion(te, ec, T)[0]
    for s in SCHEMES:
        own = {}
        for T in levels:
            state, d, fb, _shape = vt.shape_of(T, s, float(T))
            if state == "complete":
                own[T] = (d, fb)
        exc = [T for T, (d, fb) in own.items() if fb >= FALLBACK_FLOOR]
        if not exc:
            line = f"  {s:>12s}: NO level rises, peaks and decays"
        else:
            best = max(exc, key=lambda T: own[T][0])
            d, _fb = own[best]
            line = (f"  {s:>12s}: peaks at " + ", ".join(f"{T:.0f} K" for T in exc)
                    + f"; largest +{d:.2f} K at {best:.0f} K")
            if exp_peaks.get(best, 0) > 0:
                line += (f", which is {d / exp_peaks[best] * 100:.0f} % of the "
                         f"experiment's +{exp_peaks[best]:.2f} K there")
        print(line)
        skipped = [T for T in levels if T in own and T not in drawn]
        if skipped:
            print(f"  {'':>12s}  (over this scheme's own complete legs; "
                  + ", ".join(f"{T:.0f} K" for T in skipped)
                  + " is not shown in the panels because a sibling leg is missing)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
