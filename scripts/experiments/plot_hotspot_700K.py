"""The 700 K case: does a hot spot exist now? Temperature curves, as asked.

The experiment at this temperature is the one with the clearest signal, and the one
every arm so far has failed to reproduce:

    centre peaks 722.0 K at t = 720 s against a 688 K furnace   (+34 K)
    then falls 46.0 K to 676.0 K

so the plot is built around three readings of the SAME quantity: the solid centre's
absolute temperature, the furnace line it has to cross, and the decline that has to
follow. A curve that merely flattens onto the furnace has not reproduced it.

Series drawn, in the order they were produced:

    baseline        pre-fix books, analyticSphere      no hot spot
    noLTNE          exchange severed outright          +28.97 K -- diagnostic only
    rhosfix         OF property substitutions only     +12.02 K (rhos NOT the cause)
    strictgeom      PLIC per-cell radiation area       +12.10 K

All four arms are complete (the two fix arms reach t = 1200.0 s); the last two
carry the birth-enthalpy fix.

`rhosfix` does NOT carry a working rhos fix: `DSH_AX_REFRESH_RHOS` is inert on this
family (the refresh sits behind the porosity-evolution mask, which no `ax_ofcp_T*`
config arms), so its curve is `paperprop` plus the OF property substitutions in
`configs/ax_ofcp_T688_rhosfix.yaml` -- not evidence about the frozen divisor.
`strictgeom` differs from it by the surface-area mode alone, so the gap between those
two is the effect of the real PLIC area and nothing else.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from sweep_leg_guard import read_series  # noqa: E402

REF = ROOT / "data" / "reference" / "park_macro_tga"
FURN = 688.0
ARMS = [("baseline (pre-fix)", "sampling_ofcp_T688", "#1f77b4", 2.0, "-"),
        ("noLTNE (exchange severed)", "sampling_ofcp_T688_noLTNE", "#9467bd", 2.2,
         "-"),
        ("rhos fix", "sampling_ofcp_T688_rhosfix", "#d62728", 2.6, "-"),
        ("strictGeometry (PLIC area)", "sampling_ofcp_T688_strictgeom", "#2ca02c",
         2.6, "-")]


def ser(d, stem):
    t, v = read_series(ROOT / d, stem)
    return (None, None) if t is None else (np.array(t), np.array(v))


fig, axes = plt.subplots(1, 2, figsize=(16.6, 6.4))

# ---- panel 1: absolute centre temperature
ax = axes[0]
p = REF / "688K" / "experiment" / "temperature_park.csv"
rows = []
for l in p.read_text(encoding="utf-8-sig").splitlines():
    if not l.strip() or l.startswith("#"):
        continue
    parts = l.split(",")
    try:
        rows.append([float(parts[0]), float(parts[2])])
    except (ValueError, IndexError):
        continue
a = np.array(rows)
ax.plot(a[:, 0], a[:, 1], lw=3.4, color="k", zorder=8,
        label="EXPERIMENT centre")
j = int(np.argmax(a[:, 1]))
ax.plot([a[j, 0]], [a[j, 1]], "D", color="k", ms=12, zorder=9)
ax.annotate(f"experiment peaks {a[j, 1]:.0f} K = {a[j, 1] - FURN:+.0f} K over the "
            f"furnace,\nthen falls {a[j, 1] - a[-1, 1]:.0f} K",
            xy=(a[j, 0], a[j, 1]), xytext=(-160, -74), textcoords="offset points",
            fontsize=9.6, weight="bold",
            arrowprops=dict(arrowstyle="->", lw=1.4))

for lab, d, col, lw, ls in ARMS:
    tc, ts = ser(d, "TS_center_point")
    if tc is None:
        continue
    i = int(np.nanargmax(ts))
    ax.plot(tc, ts, lw=lw, color=col, ls=ls, zorder=6, label=lab)
    partial = tc[-1] < 1100.0
    ax.plot([tc[-1]], [ts[-1]], "o", color=col, ms=7, zorder=7)
    print(f"  {lab:<28s} ends at t={tc[-1]:6.0f} s, peak so far {ts[i] - FURN:+7.2f} K"
          f"{'   [STILL RUNNING]' if partial else ''}")

ax.axhline(FURN, color="k", ls="--", lw=2.6, zorder=5)
ax.text(10, FURN + 4, f"FURNACE {FURN:.0f} K -- crossing it is the hot spot",
        fontsize=10.0, weight="bold")
ax.set_xlabel("t [s]")
ax.set_ylabel("solid centre temperature [K]")
ax.set_title("700 K case: solid centre temperature", fontsize=12.5, weight="bold",
             loc="left")
ax.grid(alpha=.3)
ax.legend(fontsize=8.6, loc="lower right")
ax.set_xlim(0, 1200)

# ---- panel 2: centre minus ambient, which is the criterion
ax = axes[1]
ax.plot(a[:, 0], a[:, 1] - FURN, lw=3.4, color="k", zorder=8,
        label="EXPERIMENT centre - ambient")
ax.plot([a[j, 0]], [a[j, 1] - FURN], "D", color="k", ms=12, zorder=9)
for lab, d, col, lw, ls in ARMS:
    tc, ts = ser(d, "TS_center_point")
    if tc is None:
        continue
    ax.plot(tc, ts - FURN, lw=lw, color=col, ls=ls, zorder=6, label=lab)
    if tc[-1] < 1100.0:
        ax.annotate("truncated", xy=(tc[-1], ts[-1] - FURN),
                    xytext=(6, 6), textcoords="offset points", fontsize=8.0,
                    color=col, weight="bold", rotation=90)
ax.axhline(0, color="k", ls="--", lw=2.6, zorder=5)
ax.fill_between([0, 1200], 0, 40, color="k", alpha=.05, zorder=0)
ax.text(360, 1.0, "ABOVE this line = a HOT SPOT", fontsize=10.0, weight="bold")
ax.set_xlabel("t [s]")
ax.set_ylabel("centre MINUS ambient [K]")
ax.set_title("The criterion: does the centre clear its own furnace?",
             fontsize=12.5, weight="bold", loc="left")
ax.grid(alpha=.3)
ax.legend(fontsize=8.6, loc="upper left")
ax.set_xlim(0, 1200)

fig.suptitle("Is there a hot spot at ~700 K? (688 K furnace)", fontsize=14.5, y=.98)
fig.text(.5, .935,
         "This is the temperature where the experiment's signal is largest and every "
         "arm so far has fallen short. All four arms are complete (t = 1200 s): the "
         "experiment peaks at +34 K, the best arm reaches +12.1 K, and the arm labelled "
         "`rhosfix` varies the OF properties, not rhos.",
         ha="center", fontsize=9.5, color="0.3")
fig.tight_layout(rect=(0, 0, 1, .918))
OUT = ROOT / "_viz_flow_attribution" / "sweep"
OUT.mkdir(parents=True, exist_ok=True)
p = OUT / "hotspot_700K_fix_arms.png"
fig.savefig(p, dpi=120)
print()
print("[plot] wrote", p.relative_to(ROOT))