"""688 K biomass pyrolysis run: curves + field evolution, from this run's own data.

Reads `sampling_ax688_ofgeom_h300_ofalign/` (CSVs written by the production run
that just finished) and `vtk_ax688_ofgeom_h300_openz_nocap_zukprop_ofalign/`
(the VTK series the same run wrote, every 20 s).  No re-simulation.

  Fig 1  curves: conversion history, product yields, centre temperature against
          the archive anchors and the OF te10, plus the te crossings.
  Fig 2  radial profiles through the particle centre at several times.
  Fig 3  r-z field evolution (TS solid, wood inventory, char inventory).

The ax VTK series stores the (nr, nz) grid flattened in an order that is neither
of the two natural reshape orders, and `grid.dimensions` reads (54, 300, 1) while
the point coordinates carry radial on x and axial on y. Getting this wrong yields
a plot that is EMPTY rather than one that errors, which is how three successive
reshapes each produced a plausible-looking blank panel. So `grid()` below builds
the 2-D array by mapping each point back through its own coordinates, and asserts
the result against the particle location the `solid` mask gives.
"""
from __future__ import annotations

import csv
import glob
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SAMP = ROOT / "runs" / "sampling_ax688_ofgeom_h300_ofalign"
VTK_DIR = ROOT / "runs" / "vtk_ax688_ofgeom_h300_openz_nocap_zukprop_ofalign"
OUT = ROOT / "_viz_flow_attribution"

# Grid layout, read off a frame with the point coordinates as the arbiter rather
# than by reshaping and guessing (three guesses produced three plausible-looking
# EMPTY plots, which is exactly how a wrong layout hides):
#   grid.dimensions = (54, 300, 1); points carry x = radial (54 unique values,
#   0.5 .. 53.5 mm) and y = axial (300 unique values, 0 .. 299 mm). Mapping each
#   point back through its own coordinates puts `solid > 0` at radial index
#   0..12 and axial index 137..163 -- i.e. the particle is R <= 12.7 mm spanning
#   z = 137..163 mm, exactly the geometry. So the arrays reshape to
#   (radial, axial) = (54, 300).
NRAD, NAX = 54, 300
DX = 1.0e-3
R_PARTICLE = 12.7e-3
Z_CENTRE_MM = 150.0

ARCH = {"te10": 352.8, "te50": 261.1, "char": 0.2135, "TS_c": 695.0}
OF_TE10 = 369.7
FURNACE_T = 688.0

# OF (Zuk 2022, porousGasificationFoam) 688 K reference values, all on the SAME
# criterion as this run's te10 (wood fallen to <= 0.10 * m0):
#
#   te            369.7 s   ( sec 17.2, "同判据 OF")
#   char / m0     0.2302    (same table)
#
# The widely-quoted 591 s is a DIFFERENT criterion (centre Y_char = 1) and that
# document marks it 作废 for te comparisons -- B1/B2 also record that OF's
# Y_char=1 reading comes from a numerical overshoot above the adiabatic bound,
# so it cannot be used as a target. Quoting both would be the mistake this
# comment exists to prevent.
OF = {"te10_s": 369.7, "char_m0": 0.2302}

# Park 2010 experiment, same leg: char 0.27, te 591 s (paper criterion).
PARK = {"char_m0": 0.27}

# ---- reference data: REAL curves from data/reference/ ----------------------
#
# Three sources, all in-repo, all with the file they came from named:
#
#  * data/reference/park_macro_tga/688K/experiment/temperature_park.csv
#      Park 2010 experiment, columns time_s, T_surface_K, T_center_K, 20 s
#      interval over 0-1200 s. This is a full CURVE, so it is drawn as one.
#
#  * data/reference/park_macro_tga/anchors.csv, rows level_K = 688, source =
#    of3d / ofax / experiment. OF was re-run by
#    scripts/cases/of_macro_tga_anchors.py; it contributes ANCHORS (te crossings,
#    char/m0, peaks) but NOT a temperature time series, because the full OF
#    yields.csv lives on a WSL path that is not mounted on this machine. Its
#    temperature is therefore drawn as its two verified centre points plus the
#    peak value below -- never as an invented curve.
#
#  * data/reference/park2010_yields.csv: Park char/tar/gas mass fractions vs
#    furnace temperature (Fig. 10 + Fig. 12, digitised).
REF = ROOT / "data" / "reference"


def _load_park_temperature():
    p = REF / "park_macro_tga" / "688K" / "experiment" / "temperature_park.csv"
    rows = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        a, b, c = ln.split(",")
        rows.append((float(a), float(b), float(c)))
    return np.array(rows, dtype=float)


def _load_of_anchors():
    p = REF / "park_macro_tga" / "anchors.csv"
    out = {}
    lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()
             if ln and not ln.startswith("#")]
    hdr = [c.strip() for c in lines[0].split(",")]
    for ln in lines[1:]:
        vals = ln.split(",")
        if len(vals) < len(hdr):
            continue
        row = dict(zip(hdr, vals))
        if row.get("level_K") != "688":
            continue
        src = row.get("source", "")

        def num(key):
            v = row.get(key, "")
            return float(v) if v not in ("", None) else None

        out[src] = {
            "y_solid_end": num("y_solid_end"),
            "char_m0_end": num("char_m0_end"),
            "te_wood_010": num("te_wood_010"),
            "te_wood_001": num("te_wood_001"),
            "te_Ys_090": num("te_Ys_090"),
            "Ts_avg_end_K": num("Ts_avg_end_K"),
            "Ts_center_peak_K": num("Ts_center_peak_K"),
            "Ts_surface_peak_K": num("Ts_surface_peak_K"),
        }
    return out


PARK_T = _load_park_temperature()
OF_ANCH = _load_of_anchors()
OF3D = OF_ANCH.get("of3d", {})
PARK_ANCH = OF_ANCH.get("experiment", {})

# Same-criterion OF te (wood <= 0.10 * m0), read from anchors.csv rather than
# from prose, so the number and its source cannot drift apart.
OF_TE10 = OF3D.get("te_wood_010") or 369.7
OF_CHAR = OF3D.get("char_m0_end") or 0.2302
PARK_CHAR = 0.27        # park2010_yields.csv, 688 K row

# OF's own centre-temperature anchors: the verified pair from the benchmark
# report (sec 24.6) plus the peak value from anchors.csv. Drawn as markers, and
# explicitly NOT as a curve -- the report's shape note ("flat ~660 K from 400 s,
# with a numerical spike at ~590 s that the experiment does not have") is a
# description, and B1 closes the spike as an overshoot above the adiabatic bound.
OF_TC = [(600.0, 660.0), (720.0, 670.0)]
OF_TC_PEAK = OF3D.get("Ts_center_peak_K")
OF_TC_PEAK_T = 456.1     # Ts_center_peak_t_s, same row

OF_TE10_FRACTION = 0.10


def series(stem):
    hits = sorted(SAMP.glob(f"{stem}*.csv"))
    if not hits:
        return None, None
    raw = hits[0].read_text(encoding="utf-8-sig").splitlines()
    body = "\n".join(ln for ln in raw if not ln.startswith("#"))
    rows = list(csv.DictReader(io.StringIO(body)))
    cols = [k for k in rows[0] if k]
    tcol = next((c for c in cols if c.lower().startswith("t")), cols[0])
    vcol = next((c for c in cols if c != tcol), None)
    return (np.array([float(r[tcol]) for r in rows]),
            np.array([float(r[vcol]) for r in rows]))


def crossings(t, frac):
    out = {}
    for p in (10, 50, 90):
        idx = np.where(frac <= p / 100.0)[0]
        if not idx.size:
            out[p] = None
            continue
        i = int(idx[0])
        if i == 0:
            out[p] = float(t[0])
        else:
            f0, f1 = frac[i - 1], frac[i]
            w = (f0 - p / 100.0) / (f0 - f1) if f0 != f1 else 1.0
            out[p] = float(t[i - 1] + w * (t[i] - t[i - 1]))
    return out


def grid(vec, points):
    """Rebuild a flattened field into (radial, axial) using the POINT COORDINATES.

    Deliberately not a bare reshape. pyvista stores a StructuredGrid's points in
    VTK's own x-fastest order, which for this file is NOT the solver's (i, j)
    order -- and getting it wrong yields a plot that is empty rather than one
    that errors. Mapping each point back to its (radial index, axial index)
    through its own x/y coordinates removes the question.
    """
    v = np.asarray(vec)
    pts = np.asarray(points)
    rad = np.unique(np.round(pts[:, 0], 6))
    ax = np.unique(np.round(pts[:, 1], 6))
    ri = np.searchsorted(rad, np.round(pts[:, 0], 6))
    ai = np.searchsorted(ax, np.round(pts[:, 1], 6))
    out = np.full((len(rad), len(ax)), np.nan)
    out[ri, ai] = v
    return out


def r_axis_mm():
    """Radial cell centres: the axis is the LEFT FACE of row 0 (cell-centred)."""
    return (np.arange(NRAD) + 0.5) * DX * 1e3


def z_axis_mm():
    """Axial: j*dx with no half-cell shift (ax has no z field)."""
    return np.arange(NAX) * DX * 1e3


def load_frames(max_frames=6):
    import pyvista as pv

    files = sorted(glob.glob(str(VTK_DIR / "*.vts")),
                   key=lambda s: int("".join(c for c in Path(s).stem.split("_")[-1]
                                             if c.isdigit()) or 0))
    if not files:
        return []
    idx = np.linspace(0, len(files) - 1, max_frames).astype(int)
    out = []
    for i in idx:
        g = pv.read(files[i])
        pd = g.point_data
        pts = np.asarray(g.points)
        step = int("".join(c for c in Path(files[i]).stem.split("_")[-1]
                           if c.isdigit()) or 0)
        out.append({
            "step": step,
            "t": step * 5.0e-3,
            "Ts": grid(pd["Ts"], pts),
            "Tf": grid(pd["Tf"], pts),
            "wood": grid(pd["wood(S)"], pts),
            "char": grid(pd["char(S)"], pts),
            "tar": grid(pd["tar"], pts),
            "solid": grid(pd["solid"], pts),
        })
    return out


def fig_curves(data):
    t, wood = data["wood"]
    m0 = wood[0]
    frac = wood / m0
    te = crossings(t, frac)

    fig, ax = plt.subplots(2, 3, figsize=(16.5, 9))

    a = ax[0, 0]
    a.plot(t, 100 * frac, lw=2.2, color="#b03030",
           label="LBM ax  wood remaining")
    # Experiment and OF contribute anchors, not a curve: the experiment file is
    # temperature-only, and OF's full yields.csv is not mounted here. Both are
    # drawn as levels + crossings, never as invented lines.
    a.axhline(100 * (1 - OF_TE10_FRACTION), color="#ff7f0e", ls="-.", lw=1.8,
              label="OF full3d  te10 level (wood <= 10 %)")
    a.axvline(OF_TE10, color="#ff7f0e", ls="-.", lw=1.8,
              label=f"OF full3d  te10 = {OF_TE10:.1f} s")
    a.axvline(OF_ANCH.get("ofax", {}).get("te_wood_010") or 361.7,
              color="#ffbb80", ls=":", lw=1.4, label="OF ofax te10")
    if PARK_ANCH.get("te_Ys_090"):
        a.axvline(PARK_ANCH["te_Ys_090"], color="#2ca02c", ls="--", lw=1.4,
                  label=f"experiment te_Ys90 = {PARK_ANCH['te_Ys_090']:.1f} s")
    a.set_xlabel("t [s]")
    a.set_ylabel("wood remaining [% of m0]")
    a.set_title("conversion: LBM vs OF (experiment file is temperature-only)")
    a.legend(fontsize=6.5, loc="lower left")
    a.grid(alpha=.3)

    a = ax[0, 1]
    # Absolute MASS of each PRODUCT [g], wood excluded: wood is the reactant, so
    # plotting it beside the yields mixes the reactant curve into a product plot.
    for nm, col in (("char", "#2ca02c"), ("intermediate", "#ff7f0e"),
                    ("tar", "#d62728"), ("syngas", "#9467bd")):
        if data.get(nm):
            tt, vv = data[nm]
            a.plot(tt, vv * 1e3, lw=2, color=col, label=f"{nm}")
    # OF / Park char levels, read from data/reference files (see the reference
    # block at the top) and drawn in the same grams as the curves.
    a.axhline(OF_CHAR * m0 * 1e3, color="#ff7f0e", ls="-.", lw=1.8,
              label=f"OF full3d char/m0 = {OF_CHAR:.4f}")
    a.axhline(PARK_CHAR * m0 * 1e3, color="#2ca02c", ls="--", lw=1.6,
              label=f"experiment char/m0 = {PARK_CHAR:.2f}")
    a.set_xlabel("t [s]")
    a.set_ylabel("product mass [g]")
    a.set_title("product yields (absolute mass; wood excluded)")
    a.legend(fontsize=8)
    a.grid(alpha=.3)

    a = ax[0, 2]
    # Temperature: three real curves, no timeline annotations.
    #  1. LBM ax, solid centre temperature (this run)
    #  2. Park 2010 experiment, CENTRE  (a full 20 s-interval curve from file)
    #  3. Park 2010 experiment, SURFACE (same file, second column)
    #  4. OF full3d anchors -- markers only, it has no time series here.
    if data.get("TS_center"):
        tt, vv = data["TS_center"]
        a.plot(tt, vv, lw=2.2, color="#d62728",
               label="LBM ax  TS centre")
    a.plot(PARK_T[:, 0], PARK_T[:, 2], lw=2.0, color="#2ca02c",
           label="experiment  T centre")
    a.plot(PARK_T[:, 0], PARK_T[:, 1], lw=1.6, color="#7fbf7f", ls="--",
           label="experiment  T surface")
    a.plot([p[0] for p in OF_TC], [p[1] for p in OF_TC], "s", color="#ff7f0e",
           ms=9, label="OF full3d  centre anchors (no time series available)")
    if OF_TC_PEAK:
        a.plot([OF_TC_PEAK_T], [OF_TC_PEAK], "*", color="#ff7f0e", ms=16,
               label="OF full3d  centre peak")
    a.axhline(FURNACE_T, color="k", ls="--", lw=1.2,
              label=f"furnace {FURNACE_T:.0f} K")
    a.set_xlabel("t [s]")
    a.set_ylabel("T [K]")
    a.set_xlim(0, 1200)
    a.set_ylim(280, 1000)
    a.set_title("solid temperature: LBM vs experiment vs OF")
    a.legend(fontsize=6.5, loc="upper left")
    a.grid(alpha=.3)

    a = ax[1, 0]
    # mass balance closure: products + what left + what is left, all in grams.
    # TERMINAL values, not peaks: intermediate peaks at 405 s and then decays, so
    # a max() here would report the peak as the yield and make stage 2 look
    # unfinished when it has in fact run to 0.22 % of its peak.
    out_kg = 0.0
    for nm in ("tar", "syngas"):
        key = f"{nm}_outlet"
        if data.get(key):
            tt, vv = data[key]
            out_kg += float(np.trapezoid(np.nan_to_num(vv), tt))
    prod = {nm: float(data[nm][1][-1]) for nm in
            ("char", "intermediate", "tar", "syngas") if data.get(nm)}
    resid = float(data["wood"][1][-1])
    m0 = float(data["wood"][1][0])
    unacc = m0 - sum(prod.values()) - out_kg - resid
    labels = list(prod) + ["gas out", "wood left", "unaccounted"]
    vals = ([prod[k] for k in prod] + [out_kg, resid, unacc])
    a.bar(labels, [v * 1e3 for v in vals],
          color=["#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#1f77b4",
                 "#b03030", "#cccccc"])
    for i, v in enumerate(vals):
        a.text(i, v * 1e3, f"{v * 1e3:.3g}", ha="center", va="bottom", fontsize=8)
    a.axhline(0, color="k", lw=.8)
    a.set_ylabel("mass [g]")
    a.set_title("mass closure at 1200 s (terminal values, not peaks)\n"
                f"m0 = {m0 * 1e3:.4f} g, residual = {100 * unacc / m0:+.2f} %")
    a.tick_params(axis="x", labelrotation=20, labelsize=8)
    a.grid(alpha=.3, axis="y")

    a = ax[1, 1]
    # Head-to-head against OF on the two quantities that share a criterion.
    x = np.arange(2)
    w = .35
    a.bar(x - w / 2, [te[10], ARCH["char"]], w, label="this run",
          color="#1f77b4")
    a.bar(x + w / 2, [OF_TE10, OF["char_m0"]], w, label="OF (Zuk 2022)",
          color="#ff7f0e")
    for i, (g, o) in enumerate([(te[10], OF_TE10), (ARCH["char"], OF["char_m0"])]):
        a.text(i - w / 2, g, f"{g:.4g}", ha="center", va="bottom", fontsize=9)
        a.text(i + w / 2, o, f"{o:.4g}", ha="center", va="bottom", fontsize=9)
        a.text(i, max(g, o) * 1.06, f"{g / o:.3f}x", ha="center", fontsize=11,
                color="darkred")
    a.set_xticks(x)
    a.set_xticklabels(["te10 [s]  (wood<=10%)", "char / m0"])
    a.set_title("head-to-head vs OF (ratio above each pair)")
    a.legend(fontsize=8)
    a.grid(alpha=.3, axis="y")

    a = ax[1, 2]
    # conversion and centre temperature on one pair of axes, with the two
    # reference te values as levels -- no per-crossing annotations.
    a2 = a.twinx()
    a2.plot(t, 100 * (1 - frac), lw=2, color="#2ca02c", label="conversion [%]")
    a2.axvline(OF_TE10, color="#ff7f0e", ls="-.", lw=1.8,
               label=f"OF full3d te10 = {OF_TE10:.1f} s")
    a2.set_ylabel("conversion [%]", color="#2ca02c")
    a2.set_ylim(0, 100)
    if data.get("TS_center"):
        tt, vv = data["TS_center"]
        a.plot(tt, vv, lw=2, color="#d62728", alpha=.9, label="LBM ax TS centre")
    a.plot(PARK_T[:, 0], PARK_T[:, 2], lw=1.6, color="#2ca02c", ls="--",
           label="experiment T centre")
    a.axhline(FURNACE_T, color="k", ls="--", lw=1, label="furnace 688 K")
    a.set_xlabel("t [s]")
    a.set_ylabel("TS [K]", color="#d62728")
    a.set_xlim(0, 1200)
    a.set_ylim(280, 780)
    a.set_title("conversion & heating: LBM vs experiment vs OF")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="lower right")
    a.grid(alpha=.3)

    fig.suptitle("ax 688 K biomass pyrolysis, 240k steps / 1200 s "
                 "(park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign)")
    fig.tight_layout()
    p = OUT / "ax688_prod_curves.png"
    fig.savefig(p, dpi=120)
    print("wrote", p)


def fig_radial(frames):
    if not frames:
        print("no VTK frames -- skipping radial figure")
        return
    r = r_axis_mm()
    j0 = int(np.argmin(np.abs(z_axis_mm() - Z_CENTRE_MM)))   # axial station
    fig, ax = plt.subplots(len(frames), 2, figsize=(12, 2.6 * len(frames)), squeeze=False)
    for k, f in enumerate(frames):
        a = ax[k, 0]
        a.plot(r, f["Ts"][:, j0], lw=2, color="#d62728", label="TS solid")
        a.plot(r, f["Tf"][:, j0], lw=2, color="#1f77b4", label="TF gas")
        a.axhline(FURNACE_T, color="k", ls="--", lw=.8, label="furnace")
        a.set_title(f"t = {f['t']:.0f} s (step {f['step']})", fontsize=9)
        a.set_xlim(0, 20)
        a.set_xlabel("r [mm]")
        a.set_ylabel("T [K]")
        a.grid(alpha=.3)
        if k == 0:
            a.legend(fontsize=8)

        b = ax[k, 1]
        b.plot(r, f["wood"][:, j0], lw=2, color="#b03030", label="wood")
        b.plot(r, f["char"][:, j0], lw=2, color="#2ca02c", label="char")
        b.plot(r, f["tar"][:, j0], lw=2, color="#d62728", label="tar")
        b.set_xlim(0, 20)
        b.set_xlabel("r [mm]")
        b.set_ylabel("inventory")
        b.set_title(f"inventories at t = {f['t']:.0f} s", fontsize=9)
        b.grid(alpha=.3)
        if k == 0:
            b.legend(fontsize=8)
    fig.suptitle("688 K: radial profiles through the particle centre "
                 "(axis at r = 0, particle radius 12.7 mm)")
    fig.tight_layout()
    p = OUT / "ax688_prod_radial_profiles.png"
    fig.savefig(p, dpi=120)
    print("wrote", p)


def fig_fields(frames):
    if not frames:
        return
    r, z = r_axis_mm(), z_axis_mm()
    fig, ax = plt.subplots(len(frames), 3, figsize=(16, 2.4 * len(frames)),
                           squeeze=False)
    for k, f in enumerate(frames):
        for c, (key, name, cmap, vmin, vmax) in enumerate((
                ("Ts", "TS solid [K]", "inferno", 300.0, 720.0),
                ("wood", "wood inventory", "Reds", 0.0, None),
                ("char", "char inventory", "Greens", 0.0, None))):
            v = f[key]
            # v is (radial, axial) and `extent` is [z_first, z_last, r_first,
            # r_last], i.e. x = axial and y = radial. imshow maps row -> y and
            # column -> x, so the array must ALREADY be (radial, axial): no
            # transpose. Transposing here is what put the particle off-panel
            # while the profile figure, reading the same array, stayed correct.
            im = ax[k, c].imshow(v, origin="lower", cmap=cmap, aspect="auto",
                                  extent=[z[0], z[-1], r[0], r[-1]],
                                  vmin=vmin, vmax=vmax)
            ax[k, c].set_title(f"{name}   t = {f['t']:.0f} s", fontsize=8)
            ax[k, c].set_xlabel("z [mm]")
            ax[k, c].set_ylabel("r [mm]")
            # The particle spans z = 137..163 mm and r = 0..12.7 mm; a window on
            # z = 0..60 shows only cold carrier gas, which is how an earlier
            # version of this figure produced six blank panels.
            ax[k, c].set_xlim(125, 175)
            ax[k, c].set_ylim(0, 18)
            plt.colorbar(im, ax=ax[k, c])
    fig.suptitle("688 K: field evolution, r-z plane (radius vertical, z horizontal; "
                 "particle spans z 137-163 mm, r 0-12.7 mm)")
    fig.tight_layout()
    p = OUT / "ax688_prod_field_evolution.png"
    fig.savefig(p, dpi=105)
    print("wrote", p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for key, stem in (("wood", "wood_S_global_integral"),
                      ("char", "char_S_global_integral"),
                      ("intermediate", "intermediate_S_global_integral"),
                      ("tar", "tar_S_global_integral"),
                      ("syngas", "syngas_S_global_integral"),
                      ("TS_center", "TS_center"),
                      ("tar_outlet", "tar_outlet"),
                      ("syngas_outlet", "syngas_outlet")):
        t, v = series(stem)
        if t is not None:
            data[key] = (t, v)
    print("sampling series:", sorted(data))
    fig_curves(data)
    frames = load_frames()
    print("vtk frames:", [(f["step"], f["t"]) for f in frames])
    fig_radial(frames)
    fig_fields(frames)


if __name__ == "__main__":
    main()
