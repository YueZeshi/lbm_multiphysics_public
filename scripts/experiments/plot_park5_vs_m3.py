"""Park scheme comparison: a six-reaction family against the model-3 family.

`plot_tscan_family.py --scheme park5` answers "what does the new scheme look like",
with the same plates as before.  This plate answers the other question -- "what
actually moved" -- by putting the two schemes on one panel per furnace level, with
the same experiment and OpenFOAM references the family plates carry:

  rows        = furnace level (633 ... 879 K)
  columns     = (a) centre temperature, (b) conversion X = 1 - (wood+inter+char)/m0
  line style  = source     solid = the scheme under test,
                           dashed = model-3 (three reactions),
                           wide translucent = Park experiment,
                           dotted thin = OpenFOAM

`--scheme` picks which six-reaction family is put against the model-3 (three
reactions) baseline the repository ran until:

  park5        Park 2010 Table 3 model-1, five reactions          (default)
  park6        Park 2010 Table 10 "proposed", six reactions
  park6comsol  the same six reactions at the reference model's
               parameter-estimation initial values

The default `park5` plate keeps the name `park5_vs_m3_scheme.png` that the report
`` cites, and every string that
names the scheme renders byte-for-byte as it did before this script took a flag, so
the archived plate and its numeric table reproduce character for character.  The
other schemes write `<scheme>_vs_m3_scheme.png` into the same directory.

A level whose leg is not COMPLETE in both schemes is left out of the panels and
named on stdout, so a partial leg cannot enter the comparison as a curve (same
completeness gate as `tscan_data.leg_status`).  The palette mirrors
`plot_tscan_family.py`, so a level is the same colour in both plates.

`--levels 736` restricts the rows to the named levels and takes the x-window from
THEIR own largest endTime (default: all six levels and the family's 1500 s window,
which is the archived plate's own behaviour, unchanged).

ASCII-only prints.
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
from tscan_data import (  # noqa: E402
    OUT,
    ROOT,
    exp_centre,
    exp_mass,
    of_mass,
    of_temp,
    our_mass,
    ours,
    scan_state,
)

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--scheme", default="park5", choices=("park5", "park6", "park6comsol"),
                help="park5 = Park model-1, five reactions (Table 3, default); "
                     "park6 = Park proposed, six reactions (Table 10); "
                     "park6comsol = the same six reactions at the reference model's "
                     "parameter-estimation initial values.  The baseline this is "
                     "compared against is always m3 (Park model-3, three reactions)")
ap.add_argument("--levels", default="",
                help="comma-separated furnace levels to restrict the rows to, e.g. 736 "
                     "(default: all six).  The x-window then follows the SELECTED levels' "
                     "own largest endTime instead of the family's, which is what a "
                     "single-level check needs -- otherwise one 800 s row is drawn on a "
                     "1500 s axis.  The default path is unchanged, so the archived plates "
                     "reproduce character for character.")
args = ap.parse_args()
SCHEME = args.scheme
SELECTED = tuple(int(x) for x in args.levels.split(",") if x.strip())

# The label vocabulary mirrors `plot_tscan_family.py`, so a scheme reads the same on
# both plates.
LABEL_SCHEME = {
    "park5": "park5 (model-1, five reactions)",
    "park6": "park6 (Park proposed, six reactions)",
    "park6comsol": "park6comsol (six reactions, reference parameters)",
}[SCHEME]
SUPTITLE_SCHEME = {
    "park5": "model-1 (five reactions)",
    "park6": "park6 (Park proposed, six reactions)",
    "park6comsol": "park6comsol (six reactions, reference parameters)",
}[SCHEME]
# The plate the report `` cites must not change text
# under it, so the default scheme carries an empty note (exactly as the family
# plate's own default scheme `m3` does there); the newer schemes say which
# parameterisation they are, in the family plate's wording.
SCHEME_NOTE = {
    "park5": "",
    "park6": ("  scheme = Park 2010 Table 10 proposed (six reactions): "
              "wood->tar/gas/intermediate, intermediate->char (-300 kJ/kg), "
              "tar->char/gas"),
    "park6comsol": ("  scheme = the same six reactions at the reference model's "
                    "parameter-estimation initial values: wood->tar/gas/intermediate "
                    "(+50 kJ/kg), intermediate->char (-200 kJ/kg), tar->char/gas"),
}[SCHEME]
# Numeric-table column label for the scheme under test.  `p5` is the label every
# park5 reading in the report was taken off, so it stays `p5`.
COL_SCHEME = {"park5": "p5", "park6": "p6", "park6comsol": "p6cs"}[SCHEME]

LEVEL_COLORS = {  # mirrors plot_tscan_family.py so the two plates agree
    633: "#332288",
    688: "#117733",
    736: "#999933",
    783: "#DDCC77",
    831: "#CC6677",
    879: "#882255",
}
LW_SC, LW_M3, LW_OF, LW_EXP = 2.4, 1.8, 1.1, 4.5


def t_at(t, x, q):
    """First time a rising series reaches q, or nan.  `argmax` on the boolean mask
    is the crossing itself, so a non-monotone tail cannot move it."""
    if t is None or len(t) == 0:
        return float("nan")
    hit = np.asarray(x, float) >= q
    return float(np.asarray(t, float)[int(np.argmax(hit))]) if hit.any() else float("nan")


def curve_style(scheme, c):
    """Line style and width per source, at the level's own colour: solid and wide
    for the scheme under test, dashed and thinner for the model-3 baseline."""
    return (dict(color=c, lw=LW_M3, ls="--") if scheme == "m3"
            else dict(color=c, lw=LW_SC, ls="-"))


m3 = {s["T"]: s for s in scan_state("m3")}
alt = {s["T"]: s for s in scan_state(SCHEME)}
rows, skipped = [], []
for T in sorted(m3):
    if SELECTED and T not in SELECTED:
        continue
    ok = m3[T]["ok"] and alt[T]["ok"]
    if not ok:
        skipped.append((T, m3[T]["ok"], alt[T]["ok"]))
    rows.append((T, ok))
if not rows:
    raise SystemExit(f"--levels {args.levels!r} selected no level; have {sorted(m3)}")

print(f"  scheme comparison: {LABEL_SCHEME} vs m3 (model-3)")
print(f"  {'T':>5s}  {'m3':>10s}  {SCHEME:>10s}   plotted")
for T, ok in rows:
    tag = lambda s: ("complete" if s["ok"] else                      # noqa: E731
                     ("PARTIAL" if s["partial"] else "NOT STARTED"))
    print(f"  {T:5.0f}  {tag(m3[T]):>10s}  {tag(alt[T]):>10s}   {'yes' if ok else 'NO'}")
if skipped:
    print("\n  the panels leave out every level above that is not complete in both")
    print("  schemes -- a partial leg would enter the comparison as a half curve.")

# Headroom is set per row count: the three header lines (suptitle, the source note and
# the axes top) are placed in figure fractions, so on a one-row plate -- 3.05 in tall --
# .997 / .982 / .972 are only ~4 pt apart, the note overprints the title and the title
# is clipped by the bounding box.  A single row therefore gets a taller figure and its
# own fractions.  Every other row count keeps the geometry the six-row campaign plates
# were rendered with: their file hashes are quoted in the reports, so this must be a
# no-op for len(rows) != 1.
ONE_ROW = len(rows) == 1
FIG_H = 4.30 if ONE_ROW else 3.05 * len(rows)
TOP = .78 if ONE_ROW else .972
# NOTE_Y anchors the two-line note block; matplotlib puts a multi-line `fig.text`
# baseline at the block's first line, so the block sits ~0.04 above this value --
# measured against the rendered plate, .86 clears the .992 suptitle and still leaves
# the panel titles 25 pt of air.
NOTE_Y = .86 if ONE_ROW else .982
TITLE_Y = .992 if ONE_ROW else .997

fig, axes = plt.subplots(len(rows), 2, figsize=(13.0, FIG_H))
# A single-row plate makes `plt.subplots(1, 2)` return a 1-D array, so `axes[0]` is
# an Axes and `a_t, a_x = axes[i]` raises `TypeError: cannot unpack non-iterable
# Axes object` -- the one-row path (a `--levels 736` check) had never been taken,
# because this plate always drew all six levels.  Normalising to 2-D is a no-op for
# every other row count, so the six-row plates are untouched.
axes = np.atleast_2d(axes)
# The window is the largest canonical endTime among the rows actually drawn, so the
# default (all six) is the family's 1500 s exactly as before, while a single-level
# check gets that level's own window.
tmax = max(m3[T]["end"] for T, _ok in rows)

for i, (T, ok) in enumerate(rows):
    c = LEVEL_COLORS[T]
    a_t, a_x = axes[i]
    tv = []                      # everything drawn in the temperature panel, for ylim
    d3, r3 = m3[T]["d"], m3[T]["run"]
    dc, rc = alt[T]["d"], alt[T]["run"]

    to, o_c = of_temp(T, 4)
    a_t.plot(to, o_c, lw=LW_OF, ls=":", color="0.25", alpha=.85, zorder=2)

    te, ec = exp_centre(T)
    if te is not None:
        a_t.plot(te, ec, lw=LW_EXP, color=c, alpha=.30, zorder=1)
        ke = int(np.argmax(ec))
        a_t.plot([te[ke]], [ec[ke]], "o", ms=7, color=c, mec="0.15", mew=1.0, zorder=9)
        a_t.annotate(f"exp {ec[ke] - T:+.1f} K", (te[ke], ec[ke]),
                     textcoords="offset points", xytext=(5, 6), fontsize=8.6,
                     weight="bold", color=c)
        tv.append(ec)

    curves = []
    for d, run, scheme in ((d3, r3, "m3"), (dc, rc, SCHEME)):
        tc, vc = ours(d, "TS_center_point", run)
        if tc is not None and ok:
            curves.append((scheme, tc, vc))

    for scheme, tc, vc in curves:
        st = curve_style(scheme, c)
        a_t.plot(tc, vc, zorder=4, **st)
        tv.append(vc)

    a_t.axhline(T, color="0.6", lw=1.0, zorder=0)
    a_t.set_xlim(0, tmax)
    # OF is deliberately NOT part of the window: its overshoot is 82-306 K and lives
    # in a panel of its own on the family plate, so here it leaves the top of the
    # panel (as it does in the family plate's zoomed panel).
    a_t.set_ylim(T - 30.0, float(np.nanmax(np.concatenate(tv))) + 12.0)
    a_t.set_ylabel(f"{T} K\ncentre [K]", fontsize=9)
    a_t.grid(alpha=.3)
    a_t.set_title(f"({chr(97 + i)}) T = {T} K, centre temperature", fontsize=10.5,
                  weight="bold", loc="left")

    te_m, em = exp_mass(T)
    if te_m is not None:
        a_x.plot(te_m, 1.0 - em, lw=LW_EXP, color=c, alpha=.30, zorder=1)
    tm_o, om = of_mass(T, 5)
    a_x.plot(tm_o, 1.0 - om, lw=LW_OF, ls=":", color="0.25", alpha=.85, zorder=2)
    for d, run, scheme in ((d3, r3, "m3"), (dc, rc, SCHEME)):
        tw, uxm, _uc = our_mass(d, run)
        if tw is not None and ok:
            st = curve_style(scheme, c)
            a_x.plot(tw, 1.0 - uxm, zorder=4, **st)
    a_x.set_xlim(0, tmax)
    a_x.set_ylim(-.02, 1.02)
    a_x.set_ylabel("X = 1 - m/m0", fontsize=9)
    a_x.grid(alpha=.3)
    a_x.set_title(f"X, T = {T} K", fontsize=10.5, weight="bold", loc="left")

    if i == len(rows) - 1:
        for a in (a_t, a_x):
            a.set_xlabel("t [s]")
    if i == 0:
        a_t.plot([], [], lw=LW_SC, color="0.3", label=LABEL_SCHEME)
        a_t.plot([], [], lw=LW_M3, ls="--", color="0.3", label="m3 (three reactions)")
        a_t.plot([], [], lw=LW_OF, ls=":", color="0.3", label="OpenFOAM")
        a_t.plot([], [], lw=LW_EXP, color="0.3", alpha=.45, label="Park experiment")
        a_t.legend(fontsize=8.4, loc="lower right")

fig.suptitle(f"Park pyrolysis scheme comparison: {SUPTITLE_SCHEME} vs model-3 "
             "(three reactions)", fontsize=14.5, y=TITLE_Y)
skipped_note = "" if not skipped else (
    "  OMITTED (leg not complete in both schemes): "
    + ", ".join(f"{T:.0f} K" for T, _a, _b in skipped)
)
# One long header line does not fit across a 13 in figure: on the single-row plate the
# source sentence and the scheme sentence are split into two lines (the six-row plate
# keeps the single line it was rendered with).
_note = ("one panel per furnace level; line style = source, colour = level. "
         "Conversion is the complement of the solid mass fraction remaining."
         + SCHEME_NOTE + skipped_note)
if ONE_ROW:
    _note = ("one panel per furnace level; line style = source, colour = level. "
             "Conversion is the complement of the solid mass fraction remaining.\n"
             + SCHEME_NOTE + skipped_note)
fig.text(.5, NOTE_Y, _note, ha="center", fontsize=9.6,
         color=("0.3" if not skipped else "#b22222"))
fig.subplots_adjust(left=.075, right=.985, top=TOP, bottom=.035, hspace=.42, wspace=.22)
OUT.mkdir(parents=True, exist_ok=True)
# `park5` keeps the name the report cites; each other scheme gets its own, because a
# plate named for park5 must never be read as some other parameterisation.
p = OUT / f"{SCHEME}_vs_m3_scheme.png"
if not any(ok for _T, ok in rows):
    # Measured: with no level complete in both schemes this script still
    # saved `park6comsol_vs_m3_scheme.png` (291 kB, experiment + OpenFOAM only, every
    # LBM curve absent) and exited 0 — a plate in the real output directory whose name
    # claims a comparison it does not contain.  Refuse instead, like
    # `plot_exotherm_verdict.py` and `plot_conversion_verdict.py` do.
    print(f"\n  REFUSING to write {p.name}: no level is complete in both schemes, so the")
    print("  plate would show only the experiment and OpenFOAM under a name that claims")
    print("  a comparison.  Nothing was written.")
    raise SystemExit(1)
fig.savefig(p, dpi=110)
plt.close(fig)
print("\n[plot]", p.relative_to(ROOT))

print()
print("=" * 168)
print(f"  {'T':>5s} {'end':>6s} | {'X_exp':>6s} {'X_OF':>6s} {'X_m3':>6s} {'X_' + COL_SCHEME:>6s} "
      f"{'dX':>7s} | {'t50 exp':>8s} {'OF':>7s} {'m3':>8s} {COL_SCHEME:>7s} | {'char m3':>7s} {COL_SCHEME:>7s} "
      f"| {'dTS exp':>8s} {'m3':>7s} {COL_SCHEME:>7s} | {'t_peak exp':>10s} {'m3':>7s} {COL_SCHEME:>6s} "
      f"| {'max|dTS|':>9s}")
for T, ok in rows:
    d3, r3 = m3[T]["d"], m3[T]["run"]
    dc, rc = alt[T]["d"], alt[T]["run"]
    te, em = exp_mass(T)
    tm_o, om = of_mass(T, 5)
    _t3, u3, c3 = our_mass(d3, r3)
    _ta, ua, ca = our_mass(dc, rc)
    x3, xa = (1.0 - u3, 1.0 - ua) if (u3 is not None and ua is not None) else (None, None)

    def fmt(v, w, p=3):
        return f"{v:{w}.{p}f}" if v is not None and np.isfinite(v) else f"{'--':>{w}s}"

    # the experiment's own hot spot: (max centre - wall) and the time it happens --
    # this is the column the report's hot-spot table needs, and it is read from the
    # recorded series rather than typed in, so a re-digitised reference moves it.
    te_e, ec_e = exp_centre(T)
    dts_exp = tpk_exp = None
    if te_e is not None and len(ec_e):
        ee = np.asarray(ec_e, float)
        ke = int(np.argmax(ee))
        dts_exp, tpk_exp = float(ee[ke]) - T, float(np.asarray(te_e, float)[ke])

    if not ok or x3 is None:
        # the experiment and OpenFOAM columns do not need our legs to be complete,
        # so the hot-spot / t50 reference is printed even for a waiting level.  The
        # model-3 peak time is printed too when that leg is done: it says whether P2
        # ("the scheme under test peaks later") is even testable at this level -- a
        # peak that sits on the window end is a still-rising curve, not a peak.
        tpk3 = "     --"
        if m3[T]["ok"]:
            _t3p, _v3p = ours(d3, "TS_center_point", r3)
            if _t3p is not None and len(_t3p):
                _v3p = np.asarray(_v3p, float)
                _i = int(np.argmax(_v3p))
                _tp = float(np.asarray(_t3p, float)[_i])
                tpk3 = (f"{_tp:6.1f}" if abs(_tp - float(_t3p[-1])) > 1e-9
                        else f"{_tp:6.1f}=")
        print(f"  {T:5.0f} {m3[T]['end']:6.0f} | not complete in both schemes "
              f"(exp hot spot {fmt(dts_exp, 6, 2)} K @ {fmt(tpk_exp, 6, 1)} s; "
              f"t50 exp {fmt(t_at(te, 1.0 - em, 0.5) if te is not None else None, 6, 1)} s, "
              f"OF {fmt(t_at(tm_o, 1.0 - om, 0.5), 6, 1)} s; m3 t_peak {tpk3} s)")
        continue
    _tc3, vc3 = ours(d3, "TS_center_point", r3)
    _tca, vca = ours(dc, "TS_center_point", rc)
    tt3, vv3 = np.asarray(_tc3, float), np.asarray(vc3, float)
    tta, vva = np.asarray(_tca, float), np.asarray(vca, float)
    # P4: a leg of the scheme under test that silently reproduced its model-3 base
    # would print 0.00 K here.
    lo, hi = max(tt3[0], tta[0]), min(tt3[-1], tta[-1])
    dmax = float("nan")
    if hi > lo:
        grid = tt3[(tt3 >= lo) & (tt3 <= hi)]
        if grid.size >= 2:
            dmax = float(np.max(np.abs(np.interp(grid, tta, vva) - np.interp(grid, tt3, vv3))))
    print(f"  {T:5.0f} {m3[T]['end']:6.0f} | "
          f"{fmt(1.0 - em[-1] if te is not None else None, 6)} "
          f"{fmt(1.0 - om[-1], 6)} {fmt(x3[-1], 6)} {fmt(xa[-1], 6)} "
          f"{fmt(xa[-1] - x3[-1], 7, 4)} | "
          f"{fmt(t_at(te, 1.0 - em, 0.5) if te is not None else None, 8, 1)} "
          f"{fmt(t_at(tm_o, 1.0 - om, 0.5), 7, 1)} "
          f"{fmt(t_at(_t3, x3, 0.5), 8, 1)} {fmt(t_at(_ta, xa, 0.5), 7, 1)} | "
          f"{fmt(float(c3[-1]), 7)} {fmt(float(ca[-1]), 7)} | "
          f"{fmt(dts_exp, 8, 2)} {fmt(float(vv3.max()) - T, 7, 2)} "
          f"{fmt(float(vva.max()) - T, 7, 2)} | "
          f"{fmt(tpk_exp, 10, 1)} {fmt(float(tt3[int(np.argmax(vv3))]), 7, 1)} "
          f"{fmt(float(tta[int(np.argmax(vva))]), 6, 1)} | {fmt(dmax, 9, 2)}")
print()
print("  dTS = (peak centre temperature) - (furnace level), over each source's own")
print("  window: the experiment to its recorded end, each leg to its canonical endTime.")
print("  A negative dTS means that leg never overshot the furnace at all.")
print(f"  max|dTS| is the largest |{SCHEME} - m3| centre-temperature difference on the shared")
print(f"  time grid inside that overlap: a {SCHEME} leg that was a no-op replay of its base")
print("  (the exo_rhosfix lesson) would print 0.00 K here.")
