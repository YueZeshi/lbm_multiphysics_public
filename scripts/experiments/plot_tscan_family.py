"""All six Park macro-TGA levels on shared axes: the family view.

`plot_tscan_overlay.py` gives one panel per level, which is the right shape for
"what does this level look like".  This plate answers the other question --
"how does the family move with the furnace level" -- by putting the SIX levels on
one pair of axes:

  colour      = furnace level (633 ... 879 K)
  line style  = source        (LBM solid, OpenFOAM dashed, experiment thick grey)

Plates:
  `tscan_family_temperature.png`  (a) centre temperature, (b) centre - wall over
                                  the FULL range (where OF's 100-306 K overshoot
                                  lives), (c) the same zoomed onto the -25..+70 K
                                  band where the experiment and we actually are.
  `tscan_family_conversion.png`   (a) conversion X = 1 - m/m0 for the six levels,
                                  (b) terminal conversion vs level, three sources.

`--scheme park5` reads the Park 2010 Table 3 model-1 (five reactions) family instead
of the default model-3 one and writes the same two plates as `*_park5.png`; nothing
else changes, so the two schemes are read off the same plate shape.  The default
`m3` labels are left byte-for-byte as they were, so the plates this repository
already cites do not change text under them.

Conversion is stated as X = 1 - m/m0, i.e. the CONVERSION, which is the
complement of the "solid mass fraction remaining" the per-level plate plots.
Both are the same data; the axis direction is the only difference, and the
per-level plate's choice is legible there while X is legible here, where the
curves are meant to be ordered by how far they fall.

Data, conventions and the completeness gate come from `tscan_data` (shared with
the per-level plate, so a leg cannot be complete in one and partial in the other).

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
    levels,
    of_mass,
    of_temp,
    our_mass,
    ours,
    scan_state,
)

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--scheme", default="m3", choices=("m3", "park5", "park6", "park6comsol"),
                help="m3 = Park model-3, three reactions (default); "
                     "park5 = Park model-1, five reactions (Table 3); "
                     "park6 = Park proposed, six reactions (Table 10); "
                     "park6comsol = the same six reactions at the reference model's "
                     "parameter-estimation initial values")
args = ap.parse_args()
SCHEME = args.scheme
SFX = "" if SCHEME == "m3" else f"_{SCHEME}"
# The default scheme's labels stay byte-for-byte what they were, so the plates this
# repository already cites do not change text under them.
LABEL_US = {
    "m3": "LBM (ax, paperprop+radfix)",
    "park5": "LBM (ax, park5: Park model-1, five reactions)",
    "park6": "LBM (ax, park6: Park proposed, six reactions)",
    "park6comsol": "LBM (ax, park6comsol: six reactions, reference parameters)",
}[SCHEME]
# The terminal panel's label was historically shorter than the legend label (no
# "ax, "); kept separate so the default scheme's plates stay byte-identical.
LABEL_TERM = {
    "m3": "LBM (paperprop+radfix)",
    "park5": "LBM (ax, park5: Park model-1, five reactions)",
    "park6": "LBM (ax, park6: Park proposed, six reactions)",
    "park6comsol": "LBM (ax, park6comsol: six reactions, reference parameters)",
}[SCHEME]
SCHEME_NOTE = {
    "m3": "",
    "park5": ("  scheme = Park 2010 Table 3 model-1 (five reactions): "
              "wood->char/tar/gas + tar->char/gas"),
    "park6": ("  scheme = Park 2010 Table 10 proposed (six reactions): "
              "wood->tar/gas/intermediate, intermediate->char (-300 kJ/kg), tar->char/gas"),
    "park6comsol": ("  scheme = the same six reactions at the reference model's "
                    "parameter-estimation initial values: wood->tar/gas/intermediate "
                    "(+50 kJ/kg), intermediate->char (-200 kJ/kg), tar->char/gas"),
}[SCHEME]
SPAN_TITLE = ("(b) overshoot, full range: OF 82-306 K, ours -0.9..+8 K"
              if SCHEME == "m3" else "(b) overshoot, full range")

# colour per level; line style and width per source, so the two encodings do not
# compete.  Grey for the experiment keeps it visually "reference" in every panel.
LEVEL_COLORS = {
    633: "#332288",
    688: "#117733",
    736: "#999933",
    783: "#DDCC77",
    831: "#CC6677",
    879: "#882255",
}
LW_US, LW_OF, LW_EXP = 2.2, 1.5, 5.0
AL_EXP = 0.30

state = scan_state(SCHEME)
by_T = {s["T"]: s for s in state}
N_OK = sum(1 for s in state if s["ok"])
# A plate is an artifact that gets quoted, so an incomplete sweep must say so ON the
# plate: the repository rule is that a PARTIAL leg may not be read as a result, and a
# figure cannot carry that warning by itself.  Empty string when every leg is complete.
INTERIM = "" if N_OK == len(state) else (
    f"  INTERIM: only {N_OK}/{len(state)} legs complete -- "
    + ", ".join(f"{s['T']:.0f} K "
                + ("PARTIAL" if s["partial"] else "NOT STARTED")
                for s in state if not s["ok"])
    + "."
)
print(f"  legs complete: {N_OK}/{len(state)}")
print(f"  {'T':>5s}  {'status':<10s} {'t_end':>8s}")
for s in state:
    tag = "complete" if s["ok"] else ("PARTIAL" if s["partial"] else "NOT STARTED")
    print(f"  {s['T']:5.0f}  {tag:<10s} "
          f"{s['t_end'] if s['t_end'] is not None else float('nan'):8.0f}")
print()

if N_OK == 0:
    # Measured: with no leg of the requested scheme complete this script
    # still drew and saved both plates (experiment + OpenFOAM only, every LBM column
    # `--`) and exited 0 — a plate under a name that claims the scheme, in the same
    # directory as the real ones.  The sibling plates refuse in this situation
    # (`plot_exotherm_verdict.py` and `plot_conversion_verdict.py` name the missing
    # legs and exit 1 without writing), so this one now does the same.
    print("  REFUSING to draw a family plate: no leg of this scheme is complete, so the")
    print("  plate would carry only the experiment and OpenFOAM under a name that claims")
    print("  the scheme.  Nothing was written.")
    raise SystemExit(1)

# ---------------------------------------------------------------- temperature
fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
a_full, a_span, a_zoom = axes

for T, d, run, end, hasexp in levels(SCHEME):
    c = LEVEL_COLORS[T]
    to, o_c = of_temp(T, 4)
    a_full.plot(to, o_c, lw=LW_OF, ls="--", color=c, alpha=.9)
    a_span.plot(to, o_c - T, lw=LW_OF, ls="--", color=c, alpha=.9)

    tc, vc = ours(d, "TS_center_point", run)
    if tc is not None and by_T[T]["ok"]:
        a_full.plot(tc, vc, lw=LW_US, color=c)
        a_span.plot(tc, vc - T, lw=LW_US, color=c)
        a_zoom.plot(tc, vc - T, lw=LW_US, color=c, label=f"{T} K")

    te, ec = exp_centre(T)
    if te is not None:
        # Per-level colour, wide and translucent: the experiment sits UNDER its own
        # level's LBM curve, so a level reads as one colour and the source as
        # width/style.  Grey for all six made panel (c) six indistinguishable lines.
        a_full.plot(te, ec, lw=LW_EXP, color=c, alpha=AL_EXP, zorder=1)
        a_span.plot(te, ec - T, lw=LW_EXP - 2.0, color=c, alpha=.45, zorder=1)
        ke = int(np.argmax(ec))
        a_zoom.plot(te, ec - T, lw=LW_EXP - 1.0, color=c, alpha=.55, zorder=1)
        a_zoom.plot([te[ke]], [ec[ke] - T], "o", ms=9, color=c, mec="0.15", mew=1.1,
                    zorder=9)
        a_zoom.annotate(f"{T} exp {ec[ke] - T:+.1f}", (te[ke], ec[ke] - T),
                        textcoords="offset points", xytext=(6, 7),
                        fontsize=9.2, weight="bold", color=c)

for a in (a_full, a_span, a_zoom):
    a.grid(alpha=.3)
    a.set_xlabel("t [s]")
    a.set_xlim(0, 1500)

a_full.set_ylabel("centre temperature [K]")
a_full.set_title("(a) centre temperature, six levels, three sources", fontsize=12,
                 weight="bold", loc="left")
a_full.set_ylim(295, 1010)
a_full.plot([], [], lw=LW_US, color="0.3", label=LABEL_US)
a_full.plot([], [], lw=LW_OF, ls="--", color="0.3", label="OpenFOAM")
a_full.plot([], [], lw=LW_EXP, color="0.3", alpha=.45, label="Park experiment")
a_full.legend(fontsize=9, loc="lower right")

a_span.axhline(0, color="0.55", lw=1.2)
a_span.set_ylabel("centre - wall [K]")
a_span.set_title(SPAN_TITLE,
                 fontsize=12, weight="bold", loc="left")
a_span.set_ylim(-45, 330)
for T in (688, 736, 783, 831, 879):
    to, o_c = of_temp(T, 4)
    ko = int(np.argmax(o_c))
    a_span.annotate(f"OF {T}: {o_c[ko] - T:+.0f}", (to[ko], o_c[ko] - T),
                    textcoords="offset points", xytext=(4, 5), fontsize=8.6,
                    color=LEVEL_COLORS[T], weight="bold")
a_span.plot([], [], lw=LW_OF, ls="--", color="0.3", label="OpenFOAM")
a_span.plot([], [], lw=LW_US, color="0.3", label="LBM")
a_span.legend(fontsize=9, loc="upper left")

a_zoom.axhline(0, color="0.55", lw=1.2)
a_zoom.set_ylabel("centre - wall [K]")
a_zoom.set_title("(c) the same, zoomed to the band exp and we live in",
                 fontsize=12, weight="bold", loc="left")
a_zoom.set_ylim(-26, 72)
a_zoom.legend(fontsize=8.6, loc="upper right", ncol=3, title="LBM level",
              title_fontsize=8.6)

ATE = ("the 879 K experiment centre column steps 677 -> 845 K in 10 s at t=255..265 s "
       "(Park's own data, not smoothed)")
fig.suptitle("Park macro-TGA temperature family: six furnace levels, OpenFOAM vs LBM vs experiment",
             fontsize=15, y=.985)
fig.text(.5, .938, "colour = furnace level; solid = LBM, dashed = OpenFOAM, "
         "wide translucent = experiment.  " + ATE + SCHEME_NOTE + INTERIM, ha="center",
         fontsize=9.6, color=("#b22222" if INTERIM else "0.3"))
fig.subplots_adjust(left=.045, right=.99, top=.90, bottom=.085, wspace=.21)
OUT.mkdir(parents=True, exist_ok=True)
p1 = OUT / f"tscan_family_temperature{SFX}.png"
fig.savefig(p1, dpi=110)
plt.close(fig)
print("[plot]", p1.relative_to(ROOT))

# ----------------------------------------------------------------- conversion
fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.4))
a_fam, a_term = axes

rows = []
for T, d, run, end, hasexp in levels(SCHEME):
    c = LEVEL_COLORS[T]

    te, em = exp_mass(T)
    if te is not None:
        a_fam.plot(te, 1.0 - em, lw=LW_EXP, color=c, alpha=AL_EXP, zorder=1)

    to, om = of_mass(T, 5)
    a_fam.plot(to, 1.0 - om, lw=LW_OF, ls="--", color=c, alpha=.9)

    tw, um, uc = our_mass(d, run)
    if tw is not None and by_T[T]["ok"]:
        a_fam.plot(tw, 1.0 - um, lw=LW_US, color=c, label=f"{T} K")

    rows.append((T, end,
                 1.0 - em[-1] if te is not None else np.nan,
                 1.0 - om[-1],
                 1.0 - um[-1] if (tw is not None and by_T[T]["ok"]) else np.nan,
                 uc[-1] if (tw is not None and by_T[T]["ok"]) else np.nan))

a_fam.set_xlim(0, 1500)
a_fam.set_ylim(-.02, 1.02)
a_fam.set_xlabel("t [s]")
a_fam.set_ylabel("conversion X = 1 - (wood+intermediate+char)/m0")
a_fam.set_title("(a) conversion, six levels, three sources", fontsize=12.5,
                weight="bold", loc="left")
a_fam.grid(alpha=.3)
a_fam.plot([], [], lw=LW_US, color="0.3", label=LABEL_US)
a_fam.plot([], [], lw=LW_OF, ls="--", color="0.3", label="OpenFOAM")
a_fam.plot([], [], lw=LW_EXP, color="0.3", alpha=.45, label="Park experiment")
a_fam.legend(fontsize=9, loc="upper left")

Ts = np.array([r[0] for r in rows], float)
a_term.plot(Ts, [r[2] for r in rows], "o-", lw=2.6, ms=8, color="k", label="experiment")
a_term.plot(Ts, [r[3] for r in rows], "s--", lw=2.2, ms=7, color="#1f77b4", label="OpenFOAM")
a_term.plot(Ts, [r[4] for r in rows], "^-.", lw=2.6, ms=9, color="#d62728",
            label=LABEL_TERM)
a_term.set_xlabel("furnace level [K]")
a_term.set_ylabel("terminal conversion X")
a_term.set_title("(b) terminal conversion vs level", fontsize=12.5, weight="bold",
                 loc="left")
a_term.grid(alpha=.3)
a_term.legend(fontsize=9.5, loc="upper right")

fig.suptitle("Park macro-TGA conversion family (X = 1 - m/m0)", fontsize=15, y=.985)
fig.text(.5, .938, "colour = furnace level; solid = LBM, dashed = OpenFOAM, wide "
         "translucent = experiment.  the experiment's own end times differ per level, so X "
         "is compared at each level's canonical endTime, not at a common time"
         + SCHEME_NOTE + INTERIM,
         ha="center", fontsize=9.6, color=("#b22222" if INTERIM else "0.3"))
fig.subplots_adjust(left=.055, right=.985, top=.90, bottom=.095, wspace=.2)
p2 = OUT / f"tscan_family_conversion{SFX}.png"
fig.savefig(p2, dpi=110)
plt.close(fig)
print("[plot]", p2.relative_to(ROOT))

# -------------------------------------------------------------------- numbers
print()
print("=" * 92)
print(f"  {'T':>5s} {'end':>6s} | {'X_terminal exp':>14s} {'OF':>8s} {'LBM':>8s} "
      f"| {'char/m0 LBM':>12s}")
for T, end, xe, xo, xu, cu in rows:
    print(f"  {T:5.0f} {end:6.0f} | {xe:14.3f} {xo:8.3f} {xu:8.3f} | {cu:12.3f}")
print()
print("  centre-peak - wall [K]:")
print(f"  {'T':>5s} {'experiment':>12s} {'OpenFOAM':>10s} {'LBM':>8s}")
for T, d, run, end, hasexp in levels(SCHEME):
    te, ec = exp_centre(T)
    to, o_c = of_temp(T, 4)
    tc, vc = ours(d, "TS_center_point", run)
    he = f"{float(ec.max()) - T:+12.1f}" if te is not None else f"{'--':>12s}"
    hu = f"{float(vc.max()) - T:+8.1f}" if (tc is not None and by_T[T]["ok"]) else f"{'--':>8s}"
    print(f"  {T:5.0f} {he} {float(o_c.max()) - T:+10.1f} {hu}")
