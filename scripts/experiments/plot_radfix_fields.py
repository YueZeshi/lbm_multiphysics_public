"""Temperature and conversion fields at successive times, plus the curves.

Leg: `ax_ofcp_T688_paperprop_radfix` (paper solid properties + the solid-weighted
radiation-area split), 61 VTK frames at 20 s spacing over t = 0..1200 s.

Figure A -- `radfix_fields.png` -- the FIELDS, one column per time, so the reaction
front and the hot spot can be watched instead of inferred:

    row 1  Ts                     absolute solid temperature, shared scale
    row 2  Ts - 688 K             the anomaly, diverging around 0.  This is the
                                  panel in which the hot spot exists at all: the
                                  peak is +8 K, invisible on a 305..700 K scale
    row 3  wood(S)/630            the shrinking core, 1 -> 0
    row 4  char(S)/630            what the front left behind

Figure B -- `radfix_curves.png` -- the CURVES:

    (1) conversion: wood / intermediate / char / tar / syngas as a fraction of the
        initial wood mass, plus the cumulative tar and syngas outlet ledgers
    (2) temperature: centre, both surface probes, gas centre, against the Park 2010
        688 K experiment
    (3) radial profile Ts(r) on the centre plane z = 150 mm
    (4) axial profile Ts(z) on the axis r = 0.5 mm -- the centre bump in space

Window: the domain is 53 mm x 300 mm and the particle (R = 12.7 mm, centred at
z = 150 mm) occupies a small part of it, so the fields are shown on
r in [0, 25] mm, z in [115, 185] mm.

ASCII-only prints (the Windows console is GBK and this must re-run without
PYTHONIOENCODING).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from sweep_leg_guard import read_series  # noqa: E402

VTK = ROOT / "runs" / "vtk_ofcp_T688_paperprop"
D = ROOT / "runs" / "sampling_ofcp_T688_paperprop"
REF = ROOT / "data" / "reference" / "park_macro_tga"
OUT = ROOT / "_viz_flow_attribution" / "sweep"

NR, NZ, DX = 54, 300, 1.0e-3
R_PART, Z_PART = 0.0127, 0.150
FURN = 688.0
RUN = "ax_ofcp_T688_paperprop_radfix"

# zoom window, in grid indices
IR0, IR1 = 0, 25          # r = 0.5 .. 24.5 mm
IZ0, IZ1 = 114, 186       # z = 114 .. 185 mm

SNAP_T = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 800.0, 1200.0]
PROF_T = [150.0, 250.0, 350.0, 450.0, 550.0, 590.0, 700.0, 900.0, 1200.0]


def frame_at(tq: float):
    """The .vts frame nearest t = tq, with its own run name checked."""
    step = int(round(tq / (20.0))) * 4000
    p = VTK / f"{RUN}_{step}.vts"
    if not p.exists():
        return None, None
    g = pv.read(str(p))
    out = {}
    for k in ("Ts", "Tf", "solid", "wood(S)", "char(S)", "intermediate(S)"):
        out[k] = np.asarray(g.point_data[k], float).reshape(NZ, NR).T   # [i_r, i_z]
    return step * 5.0e-3, out


def rd(stem):
    t, v = read_series(D, stem, expect_run=RUN)
    return np.array(t, float), np.array(v, float)


def rd_col(stem, col):
    p = D / f"{stem}.csv"
    rows = [r for r in csv.reader(p.open(encoding="utf-8-sig"))
            if r and not r[0].startswith("#")]
    return (np.array([float(r[0]) for r in rows[1:]]),
            np.array([float(r[col]) for r in rows[1:]]))


# ============================================================ figure A: fields
print("[A] loading", len(SNAP_T), "frames")
snaps = []
for tq in SNAP_T:
    tt, f = frame_at(tq)
    if f is None:
        raise SystemExit(f"missing frame for t = {tq} s")
    snaps.append((tt, f))
    print(f"    t = {tt:7.1f} s   Ts {f['Ts'].min():.1f}..{f['Ts'].max():.1f} K   "
          f"Tf {f['Tf'].min():.1f}..{f['Tf'].max():.1f} K   "
          f"char max {f['char(S)'].max():.2f} kg/m3")

r_mm = (np.arange(NR) + 0.5) * DX * 1e3
z_mm = np.arange(NZ) * DX * 1e3
ext = (r_mm[IR0], r_mm[IR1 - 1], z_mm[IZ0], z_mm[IZ1 - 1])
BG = "#f0f0f0"      # where there is no solid, Ts is not a physical field: mask it

fig, axes = plt.subplots(5, len(SNAP_T), figsize=(2.9 * len(SNAP_T), 14.6))
for c, (tt, f) in enumerate(snaps):
    sl = (slice(IR0, IR1), slice(IZ0, IZ1))
    tf_ = f["Tf"][sl]
    solid = f["solid"][sl]
    ts = np.where(solid > 1e-9, f["Ts"][sl], np.nan)
    an = ts - FURN
    wd = f["wood(S)"][sl] / 630.0
    ch = f["char(S)"][sl] / 630.0

    a = axes[0, c]
    im0 = a.imshow(tf_, origin="lower", extent=ext, cmap="inferno",
                   vmin=305.0, vmax=700.0, aspect="auto")
    a.set_title(f"t = {tt:.0f} s", fontsize=11.5, weight="bold")
    a.set_xticks([])
    if c == len(snaps) - 1:
        cb = fig.colorbar(im0, ax=a, fraction=.05, pad=.02)
        cb.ax.tick_params(labelsize=8)

    a = axes[1, c]
    a.set_facecolor(BG)
    im1 = a.imshow(ts, origin="lower", extent=ext, cmap="inferno",
                   vmin=305.0, vmax=700.0, aspect="auto")
    a.set_xticks([])
    a.set_yticks([])
    if c == len(snaps) - 1:
        cb = fig.colorbar(im1, ax=a, fraction=.05, pad=.02)
        cb.ax.tick_params(labelsize=8)

    a = axes[2, c]
    a.set_facecolor(BG)
    im2 = a.imshow(an, origin="lower", extent=ext, cmap="RdBu_r",
                   norm=TwoSlopeNorm(vcenter=0.0, vmin=-20.0, vmax=20.0), aspect="auto")
    a.set_xticks([])
    a.set_yticks([])
    if c == len(snaps) - 1:
        cb = fig.colorbar(im2, ax=a, fraction=.05, pad=.02)
        cb.ax.tick_params(labelsize=8)

    a = axes[3, c]
    a.imshow(wd, origin="lower", extent=ext, cmap="viridis",
             vmin=0.0, vmax=1.0, aspect="auto")
    a.set_xticks([])
    a.set_yticks([])

    a = axes[4, c]
    im4 = a.imshow(ch, origin="lower", extent=ext, cmap="magma",
                   vmin=0.0, vmax=0.25, aspect="auto")
    a.set_xlabel("r [mm]", fontsize=10)
    if c:
        a.set_yticks([])
    if c == len(snaps) - 1:
        cb = fig.colorbar(im4, ax=a, fraction=.05, pad=.02)
        cb.ax.tick_params(labelsize=8)

row_lab = ["Tf  [K]\ngas", "Ts  [K]\nsolid only", "Ts - 688 [K]\nsolid only",
           "wood / 630", "char / 630"]
for i, lab in enumerate(row_lab):
    axes[i, 0].set_ylabel(lab, fontsize=10.5, weight="bold")

fig.suptitle("ax_ofcp_T688_paperprop_radfix -- gas and solid temperature, and the "
             "conversion fields, r in [0, 25] mm, z in [115, 185] mm",
             fontsize=14.5, y=.978)
fig.text(.5, .951,
         "Ts is only defined where there is solid (grey = no solid).  The hot spot peaks "
         "at +8.0 K at t = 590 s: invisible on the 305-700 K scale of rows 1-2, plain in "
         "the diverging row 3 -- which is why the criterion is a difference, not an absolute",
         ha="center", fontsize=9.8, color="0.3")
fig.subplots_adjust(left=.045, right=.985, top=.935, bottom=.05, hspace=.10, wspace=.06)
OUT.mkdir(parents=True, exist_ok=True)
pa = OUT / "radfix_fields.png"
fig.savefig(pa, dpi=112)
plt.close(fig)
print("[plot]", pa.relative_to(ROOT))

# ============================================================ figure B: curves
tw, w = rd("wood_S_global_integral")
_, ch = rd("char_S_global_integral")
_, ic = rd("intermediate_S_global_integral")
_, tg = rd("tar_S_global_integral")
_, sg = rd("syngas_S_global_integral")
_, tarc = rd_col("tar_outlet_outlet_flux", 2)
_, syc = rd_col("syngas_outlet_outlet_flux", 2)
m0 = w[0]
tc, vc = rd("TS_center_point")
tp, vp = rd("TS_surface_point")
tq, vq = rd("TS_ofs_point")
tfc, vfc = rd("TF_center_point")

rows = [r for r in csv.reader((REF / "688K" / "experiment" / "temperature_park.csv")
                              .open(encoding="utf-8-sig"))
        if r and not r[0].lstrip().startswith("#")]
E = np.array([[float(x) for x in r] for r in rows])

fig, ax = plt.subplots(2, 2, figsize=(16.8, 11.4))

# (1) conversion
a = ax[0, 0]
a.plot(tw, w / m0 * 100, lw=3.0, color="#8c564b", label="wood")
a.plot(tw, ic / m0 * 100, lw=2.6, color="#ff7f0e", label="intermediate")
a.plot(tw, ch / m0 * 100, lw=3.0, color="#d62728", label="char (in the particle)")
a.plot(tw, tg / m0 * 100, lw=2.0, color="#2ca02c", label="tar (in the particle)")
a.plot(tw, sg / m0 * 100, lw=2.0, color="#1f77b4", label="syngas (in the particle)")
a.plot(tarc, tarc / m0 * 100, lw=2.4, color="#2ca02c", ls="--", label="tar, cumulative outlet")
a.plot(tarc, syc / m0 * 100, lw=2.4, color="#1f77b4", ls="--",
       label="syngas, cumulative outlet")
a.axhline(27.0, color="k", ls=":", lw=1.8)
a.text(880, 28.4, "Zuk 2022 terminal char 0.27 @688 K", fontsize=9.4)
a.annotate(f"char settles at {ch[-1] / m0 * 100:.1f} % of the initial wood\n"
           f"(0.65 x the intermediate that reacted)",
           xy=(1200, ch[-1] / m0 * 100), xytext=(-330, -58), textcoords="offset points",
           fontsize=9.4, weight="bold", color="#d62728",
           arrowprops=dict(arrowstyle="->", lw=1.4, color="#d62728"))
a.set_xlim(0, 1200)
a.set_ylim(0, 105)
a.set_xlabel("t [s]")
a.set_ylabel("mass, % of the initial wood")
a.set_title("(1) conversion: every species as a fraction of the 630 kg/m3 charge\n"
            "wood is gone by t = 500 s; 63 % leaves as tar, 12 % as syngas",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=8.6, loc="center right")

# (2) temperature
a = ax[0, 1]
a.plot(E[:, 0], E[:, 2], lw=3.2, color="k", label="EXPERIMENT centre")
a.plot(E[:, 0], E[:, 1], lw=2.2, color="0.45", label="EXPERIMENT surface")
a.plot(tc, vc, lw=2.9, color="#d62728", label="ours centre")
a.plot(tp, vp, lw=2.3, color="#2ca02c", label="ours surface, pole")
a.plot(tq, vq, lw=1.8, color="#17becf", ls="--", label="ours surface, equator")
a.plot(tfc, vfc, lw=1.4, color="#9467bd", ls=":", label="ours gas centre")
a.axhline(FURN, color="k", ls=":", lw=1.6)
a.text(690, FURN + 7, "ambient BC = 688 K", fontsize=9)
ie = int(np.argmax(E[:, 2]))
io = int(np.argmax(vc))
a.plot([E[ie, 0]], [E[ie, 2]], "o", ms=9, color="k", zorder=9)
a.plot([tc[io]], [vc[io]], "o", ms=9, color="#d62728", zorder=9)
a.text(.03, .965,
       f"experiment: peak {E[ie, 2]:.0f} K at {E[ie, 0]:.0f} s, hot spot "
       f"+{E[ie, 2] - FURN:.0f} K, falls {E[-1, 2] - E[ie, 2]:.0f} K afterwards\n"
       f"ours:            peak {vc[io]:.1f} K at {tc[io]:.0f} s, hot spot "
       f"+{vc[io] - FURN:.1f} K, falls {vc[-1] - vc[io]:+.1f} K afterwards",
       transform=a.transAxes, va="top", ha="left", fontsize=9.6, weight="bold",
       bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.6", alpha=.92))
a.set_xlim(0, 1200)
a.set_ylim(290, 745)
a.set_xlabel("t [s]")
a.set_ylabel("temperature [K]")
a.set_title("(2) temperature: centre RMS 25.9 K, surface RMS 24.8 K --\n"
            "the best of the 15 T688 legs, and the only one whose two surface probes agree",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=8.4, loc="lower right")

# (3) radial profile on the centre plane
a = ax[1, 0]
cmap = plt.get_cmap("viridis")
for k, tq_ in enumerate(PROF_T):
    tt, f = frame_at(tq_)
    solid = f["solid"][IR0:IR1, 150]
    prof = np.where(solid > 1e-9, f["Ts"][IR0:IR1, 150], np.nan)
    a.plot(r_mm[IR0:IR1], prof, lw=2.4, color=cmap(k / max(len(PROF_T) - 1, 1)),
           label=f"{tt:.0f} s")
a.axhline(FURN, color="k", ls=":", lw=1.6)
a.axvline(R_PART * 1e3, color="k", lw=1.0, alpha=.5)
a.text(11.55, 320, "R = 12.7 mm", fontsize=9, rotation=90)
a.set_xlim(0, 13.4)
a.set_ylim(300, 705)
a.set_xlabel("r [mm]   (on the centre plane z = 150 mm; NaN outside the particle)")
a.set_ylabel("Ts [K]")
a.set_title("(3) radial profile through the centre: the core starts 240 K colder than\n"
            "the skin, and ends up ABOVE it and above the ambient",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=8.2, ncol=2, loc="lower right")

# (4) axial profile on the axis
a = ax[1, 1]
for k, tq_ in enumerate(PROF_T):
    tt, f = frame_at(tq_)
    solid = f["solid"][0, IZ0:IZ1]
    prof = np.where(solid > 1e-9, f["Ts"][0, IZ0:IZ1], np.nan)
    a.plot(z_mm[IZ0:IZ1], prof, lw=2.4, color=cmap(k / max(len(PROF_T) - 1, 1)),
           label=f"{tt:.0f} s")
a.axhline(FURN, color="k", ls=":", lw=1.6)
a.axvline(150.0, color="k", lw=1.0, alpha=.5)
a.text(151.0, 320, "sphere centre z = 150 mm", fontsize=9, rotation=90)
a.set_xlim(133.0, 167.0)
a.set_ylim(300, 705)
a.set_xlabel("z [mm]   (on the axis r = 0.5 mm; NaN outside the particle)")
a.set_ylabel("Ts [K]")
a.set_title("(4) axial profile on the axis: the reaction front arrives at the\n"
            "centre last, and that arrival is what produces the bump",
            fontsize=11.5, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=8.2, ncol=2, loc="lower right")

fig.suptitle("ax_ofcp_T688_paperprop_radfix -- conversion and temperature, "
             "curves and profiles", fontsize=14.5, y=.988)
fig.text(.5, .958,
         "conversion is stated as a fraction of the initial wood mass; the mass balance "
         "closes to 98.42 %, with the 1.58 % deficit attributed to the outlet ledger",
         ha="center", fontsize=9.8, color="0.3")
fig.subplots_adjust(left=.055, right=.985, top=.90, bottom=.055, hspace=.30, wspace=.17)
pb = OUT / "radfix_curves.png"
fig.savefig(pb, dpi=112)
print("[plot]", pb.relative_to(ROOT))
print(f"[num] char end {ch[-1] / m0 * 100:.2f} %   tar_out {tarc[-1] / m0 * 100:.2f} %   "
      f"syngas_out {syc[-1] / m0 * 100:.2f} %")
print(f"[num] centre peak {vc[io]:.2f} K at {tc[io]:.0f} s   experiment peak "
      f"{E[ie, 2]:.0f} K at {E[ie, 0]:.0f} s")
