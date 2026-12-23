"""Park macro-TGA overlay: OpenFOAM / our LBM / experiment, at six temperatures.

Three plates:
  `tscan_temperature.png`  2x3, one panel per level: surface and centre, all three sources
  `tscan_conversion.png`   2x3, one panel per level: solid mass fraction and char yield
  `tscan_summary.png`      1x3, the level-to-level trends

Sources and their own conventions, which are NOT the same and are therefore kept
separate rather than silently reconciled:

  experiment  data/reference/park_macro_tga/<T>K/experiment/
                temperature_park.csv  (time_s, T_surface_K, T_center_K) -- 633/688/879 only
                massdrop_<T>K_column.csv (time_s, m_over_m0)          -- all six
              the experiment's set temperature differs from the sim wall by up to
              5 K (633/638, 688/683); the wall temperature is the sim's.
  experiment  data/reference/park_macro_tga/fig3/park_fig3_T<T>_{center,surface}.csv
              (time_s, T_K) -- 783 and 831, the two levels with no reference file.
              Digitised from Park Fig. 3, which is VECTOR in
              data/reference/zotero/park2010.pdf page 5 (data path stroke 0.4,
              frame/ticks 0.5, plot box px 42..550 / py 294..754, x ticks
              0..1200 s, y ticks 300..900 K).  Extracted by _tmp/fig3_extract.py,
              which concatenates the PDF's own path chunks (the figure splits
              every curve at t = 201/401/601/801/1001 s; chunk ends coincide
              EXACTLY, max gap < 1e-6 px).  Validated four ways against
              independent records, all within 0.5 K: 633 centre 636.92 K / t=960 s
              vs 637.00 / 940; 688 centre 722.42 / 719.9 vs 722.00 / 720;
              879 centre 862.58 / 354 vs 863.00 / 335; 736 centre 794.40 / 434.9
              vs COMSOL 794.57 / 433.7.
  experiment  docs/comsol/pyrolysis_wood_experimental_data_T_{center,middle,surface}.txt
              (time_s ; T_K, `;`-separated) -- the 736 K level ONLY, and the only
              level of the six with a THIRD (middle) radial record.  Conditions from
              docs/comsol/pyrolysis_wood_experimental_conditions_parameters.txt:
              T0 310 K, T_furnace 736 K, T_gas 670 K, hconv 5 W/m^2/K (bounds 1..100).
              NOTE the initial gradient runs the way physics says: SURFACE starts
              hottest (320.92 K), centre coldest (305.88), middle between (312.48).
              Its centre overshoot is the LARGEST in the whole dataset (+58.57 K at
              t=433.7 s), and it is the only reference curve whose overshoot we can
              compare against a same-temperature run of ours with three probes.
  OF          <T>K/ofax/  porousGasificationFoam 8, wedge, 4180 cells
                temperature_probes_1s.csv  time_s, T_gas_{center,mid,surface},
                                          Ts_solid_{center,mid,surface}
                mass_yields.csv           m_total_m0, m_char_m0, ...
              probes at r = 0.4 / 6.25 / 12.2 mm
  LBM (ours)  sampling_ofcp_T<T>_paperprop/  (688: sampling_ofcp_T688_paperprop)
                TS_center / TS_ofm / TS_ofs   at r = 0 / 6.25 / 12.2 mm
              i.e. the SAME three radii as the OF probes, which is what they were
              built for.  The centre differs by 0.4 mm (OF avoids the axis).

Conversion is stated as solid mass / initial solid mass, which is what all three
sources report.  For ours it is (wood + intermediate + char)/m0 from the global
integrals, m0 being the t=0 value.

ASCII-only prints.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tscan_data import (  # noqa: E402
    C_EXP,
    C_OF,
    C_US,
    LEVELS,
    LS_OF,
    LS_US,
    OUT,
    ROOT,
    csv_rows,
    exp_mass,
    exp_temp,
    exp_temp_comsol,
    exp_temp_fig3,
    leg_status,
    of_mass,
    of_temp,
    our_mass,
    ours,
)

have = []
for T, d, run, end, hasexp in LEVELS:
    tw, um, uc = our_mass(d, run)
    ok, partial = leg_status(None if tw is None else tw[-1], end)
    have.append((ok, partial))
    print(f"  T{T}: ours={'complete' if ok else ('PARTIAL to %.0f s' % tw[-1] if partial else 'NOT STARTED')}"
          f"  endTime={end:g}s  experiment_T={'yes' if hasexp else 'no'}")

# ============================================================ temperature plate
fig, axes = plt.subplots(2, 3, figsize=(17.6, 10.4))
for ax, (T, d, run, end, hasexp), (ok, partial) in zip(axes.ravel(), LEVELS, have):
    ax.axhline(T, color="0.6", ls=":", lw=1.6)
    ax.text(0.985 * end, T + 8, f"wall {T} K", fontsize=8.6, ha="right", color="0.35")

    te, es, ec = exp_temp(T)
    if te is not None:
        ax.plot(te, ec, lw=3.4, color=C_EXP, label="EXPERIMENT centre", zorder=9)
        ax.plot(te, es, lw=2.0, color=C_EXP, alpha=.45, label="EXPERIMENT surface", zorder=8)
    elif T == 736:
        # The 736 K level's reference carries THREE radial records; draw all three
        # so the panel shows the same internal gradient the probes do.
        cc = exp_temp_comsol()
        if cc is not None:
            tc_, v_c, tm_, v_m, ts_, v_s = cc
            ax.plot(tc_, v_c, lw=3.4, color=C_EXP, label="EXPERIMENT centre", zorder=9)
            ax.plot(tm_, v_m, lw=2.4, color=C_EXP, alpha=.75, label="EXPERIMENT middle", zorder=8.5)
            ax.plot(ts_, v_s, lw=2.0, color=C_EXP, alpha=.45, label="EXPERIMENT surface", zorder=8)
            te, ec = tc_, v_c
    else:
        # 783 and 831 have no reference file; their curves come from Park Fig. 3.
        f3 = exp_temp_fig3(T)
        if f3 is not None:
            tc_, v_c, ts_, v_s = f3
            ax.plot(tc_, v_c, lw=3.4, color=C_EXP, label="EXPERIMENT centre (Fig.3)", zorder=9)
            ax.plot(ts_, v_s, lw=2.0, color=C_EXP, alpha=.45,
                    label="EXPERIMENT surface (Fig.3)", zorder=8)
            te, ec = tc_, v_c

    to, o_c = of_temp(T, 4)
    _, o_s = of_temp(T, 6)
    ax.plot(to, o_c, lw=2.0, color=C_OF, ls=LS_OF, label="OF centre", zorder=6)
    ax.plot(to, o_s, lw=1.4, color=C_OF, ls=":", alpha=.8, label="OF surface", zorder=5)

    tc, vc = ours(d, "TS_center_point", run)
    tq, vq = ours(d, "TS_ofs_point", run)
    if tc is not None:
        lw, al, lb = (2.6, 1.0, "LBM centre") if ok else (1.2, .5, "LBM centre (PARTIAL)")
        ax.plot(tc, vc, lw=lw, color=C_US, ls=LS_US, alpha=al, label=lb, zorder=7)
    if tq is not None:
        ax.plot(tq, vq, lw=1.6 if ok else 0.9, color=C_US, ls=":", alpha=.85 if ok else .4,
                label="LBM surface", zorder=6)

    if tc is not None and ok:
        k = int(np.argmax(vc))
        ax.plot([tc[k]], [vc[k]], "o", ms=8, color=C_US, zorder=10)
    ko = int(np.argmax(o_c))
    ax.plot([to[ko]], [o_c[ko]], "o", ms=7, color=C_OF, zorder=9)
    if te is not None:
        ke = int(np.argmax(ec))
        ax.plot([te[ke]], [ec[ke]], "o", ms=8, color=C_EXP, zorder=11)

    txt = []
    if te is not None:
        txt.append(f"exp  {ec[ke]:.0f} K ({ec[ke] - T:+.0f})")
    txt.append(f"OF   {o_c[ko]:.0f} K ({o_c[ko] - T:+.0f})")
    if tc is not None:
        txt.append(f"LBM  {vc[k]:.0f} K ({vc[k] - T:+.0f})" if ok
                   else f"LBM  PARTIAL to {tc[-1]:.0f} s")
    ax.text(.03, .965, "centre peak (hot spot)\n" + "\n".join(txt), transform=ax.transAxes,
            va="top", ha="left", fontsize=8.8, weight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6", alpha=.93))

    ax.set_xlim(0, end)
    ax.set_ylim(295, max(1000, float(o_c.max()) * 1.05))
    ax.set_xlabel("t [s]")
    ax.set_ylabel("temperature [K]")
    ax.set_title(f"{T} K level  (endTime {end:g} s)", fontsize=11.5, weight="bold", loc="left")
    ax.grid(alpha=.3)
    # A legend on EVERY panel: the first version had it only on the first, which
    # leaves five panels unreadable.
    ax.legend(fontsize=7.2, loc="lower right", ncol=2, framealpha=.9)
    if T == 879:
        # The source data itself steps: the centre column reads 677 K at t=255 s and
        # 845 K at t=265 s.  Marked rather than smoothed -- it is Park's data, and the
        # "no overshoot" reading (centre never exceeds the 879 K wall) is robust to it.
        ax.annotate("experiment centre steps\n677 -> 845 K in 10 s\n(source data, not plotted)",
                    xy=(265, 845), xytext=(-30, -96), textcoords="offset points",
                    fontsize=7.8, weight="bold", color="0.25",
                    arrowprops=dict(arrowstyle="->", lw=1.1, color="0.35"))
fig.suptitle("Park macro-TGA: temperature, OpenFOAM vs LBM vs experiment, six levels",
             fontsize=14.4, y=.985)
fig.text(.5, .952,
         "OF's centre overshoots the wall by hundreds of K at every level above 633 K; "
         "the experiment overshoots by tens; ours by single digits",
         ha="center", fontsize=9.8, color="0.3")
fig.subplots_adjust(left=.05, right=.985, top=.925, bottom=.055, hspace=.26, wspace=.16)
OUT.mkdir(parents=True, exist_ok=True)
p1 = OUT / "tscan_temperature.png"
fig.savefig(p1, dpi=110)
plt.close(fig)
print("[plot]", p1.relative_to(ROOT))

# ============================================================ conversion plate
fig, axes = plt.subplots(2, 3, figsize=(17.6, 10.4))
for ax, (T, d, run, end, hasexp), (ok, partial) in zip(axes.ravel(), LEVELS, have):
    te, em = exp_mass(T)
    if te is not None:
        ax.plot(te, em, lw=3.4, color=C_EXP, label="EXPERIMENT m/m0", zorder=9)
    to, om = of_mass(T, 5)
    ax.plot(to, om, lw=2.2, color=C_OF, ls=LS_OF, label="OF m_total/m0", zorder=7)
    _, oc = of_mass(T, 8)      # 8 = m_char_m0, NOT 9 (9 = m_gas_plus_tar_m0)
    ax.plot(to, oc, lw=1.4, color=C_OF, ls=":", alpha=.85, label="OF m_char/m0", zorder=6)

    tw, um, uc = our_mass(d, run)
    if tw is not None:
        lw, al, lb = (2.6, 1.0, "LBM (w+i+c)/m0") if ok else (1.2, .5, "LBM (PARTIAL)")
        ax.plot(tw, um, lw=lw, color=C_US, ls=LS_US, alpha=al, label=lb, zorder=8)
        ax.plot(tw, uc, lw=1.4 if ok else .9, color=C_US, ls=":", alpha=.85 if ok else .4,
                label="LBM char/m0", zorder=7)

    row = [f"terminal m/m0   exp {em[-1]:.3f} @{te[-1]:.0f}s" if te is not None else None,
           f"OF {om[-1]:.3f} @{to[-1]:.0f}s"]
    if tw is not None:
        row.append(f"LBM {um[-1]:.3f} @{tw[-1]:.0f}s" if ok
                   else f"LBM PARTIAL to {tw[-1]:.0f}s (of {end:g})")
    ax.text(.03, .04, "\n".join(x for x in row if x), transform=ax.transAxes,
            va="bottom", ha="left", fontsize=8.8, weight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6", alpha=.93))

    ax.set_xlim(0, end)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("solid mass / initial solid mass")
    ax.set_title(f"{T} K level", fontsize=11.5, weight="bold", loc="left")
    ax.grid(alpha=.3)
    ax.legend(fontsize=7.2, loc="upper right", ncol=2, framealpha=.9)
fig.suptitle("Park macro-TGA: conversion, OpenFOAM vs LBM vs experiment, six levels",
             fontsize=14.4, y=.985)
fig.text(.5, .952, "solid mass fraction remaining; the experiment's own end times differ "
         "per level and are printed in each panel", ha="center", fontsize=9.8, color="0.3")
fig.subplots_adjust(left=.05, right=.985, top=.925, bottom=.055, hspace=.26, wspace=.16)
p2 = OUT / "tscan_conversion.png"
fig.savefig(p2, dpi=110)
plt.close(fig)
print("[plot]", p2.relative_to(ROOT))

# ============================================================ summary plate
fig, ax = plt.subplots(1, 3, figsize=(17.6, 5.4))
Ts, hs_e, hs_o, hs_u = [], [], [], []
ch_e, ch_o, ch_u = [], [], []
t50_e, t50_o, t50_u = [], [], []
for (T, d, run, end, hasexp), (ok, partial) in zip(LEVELS, have):
    te, es, ec = exp_temp(T)
    if te is None and T == 736:
        _cc = exp_temp_comsol()
        if _cc is not None:
            te, ec = _cc[0], _cc[1]      # centre only: the hot-spot trend is a centre quantity
    if te is None:
        _f3 = exp_temp_fig3(T)
        if _f3 is not None:
            te, ec = _f3[0], _f3[1]      # Fig. 3 digitisation, centre only
    to, o_c = of_temp(T, 4)
    tc, vc = ours(d, "TS_center_point", run)
    Ts.append(T)
    hs_e.append(float(ec.max()) - T if te is not None else np.nan)
    hs_o.append(float(o_c.max()) - T)
    hs_u.append(float(vc.max()) - T if (tc is not None and ok) else np.nan)
    te2, em = exp_mass(T)
    to2, om = of_mass(T, 5)
    tw, um, uc = our_mass(d, run)
    ch_e.append(em[-1] if te2 is not None else np.nan)
    ch_o.append(om[-1])
    ch_u.append(um[-1] if (tw is not None and ok) else np.nan)

    def x50(t, y):
        if t is None:
            return np.nan
        for k in range(1, len(y)):
            if y[k - 1] > 0.5 >= y[k]:
                return t[k - 1] + (0.5 - y[k - 1]) / (y[k] - y[k - 1]) * (t[k] - t[k - 1])
        return np.nan

    t50_e.append(x50(te2, em))
    t50_o.append(x50(to2, om))
    t50_u.append(x50(tw, um) if ok else np.nan)

Ts = np.array(Ts, float)
a = ax[0]
a.axhline(0, color="0.6", lw=1.2)
a.plot(Ts, hs_e, "o-", lw=2.6, ms=8, color=C_EXP, label="experiment")
a.plot(Ts, hs_o, "s--", lw=2.2, ms=7, color=C_OF, label="OF")
a.plot(Ts, hs_u, "^-.", lw=2.6, ms=9, color=C_US, label="LBM (paperprop+radfix)")
a.set_xlabel("furnace level [K]")
a.set_ylabel("centre peak - wall [K]")
a.set_title("(1) hot spot: OF overshoots by 80-310 K,\nthe experiment by tens, ours by single digits",
            fontsize=11, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=9)

a = ax[1]
try:
    y = np.array([[float(x) for x in r] for r in csv_rows(ROOT / "data/reference/park2010_yields.csv")[1:]])
    a.plot(y[:, 0], y[:, 1], "d:", lw=2.0, ms=7, color="#7f7f7f", label="Park Fig10 digitized")
except Exception:                                             # noqa: BLE001
    pass
a.plot(Ts, ch_e, "o-", lw=2.6, ms=8, color=C_EXP, label="experiment terminal")
a.plot(Ts, ch_o, "s--", lw=2.2, ms=7, color=C_OF, label="OF terminal")
a.plot(Ts, ch_u, "^-.", lw=2.6, ms=9, color=C_US, label="LBM terminal")
a.set_xlabel("furnace level [K]")
a.set_ylabel("terminal solid mass / m0")
a.set_title("(2) conversion extent vs temperature", fontsize=11, weight="bold", loc="left")
a.grid(alpha=.3)
a.legend(fontsize=9)

a = ax[2]
a.plot(Ts, t50_e, "o-", lw=2.6, ms=8, color=C_EXP, label="experiment")
a.plot(Ts, t50_o, "s--", lw=2.2, ms=7, color=C_OF, label="OF")
a.plot(Ts, t50_u, "^-.", lw=2.6, ms=9, color=C_US, label="LBM")
a.set_yscale("log")
a.set_xlabel("furnace level [K]")
a.set_ylabel("t at m/m0 = 0.5 [s]")
a.set_title("(3) conversion timescale vs temperature", fontsize=11, weight="bold", loc="left")
a.grid(alpha=.3, which="both")
a.legend(fontsize=9)

fig.suptitle("Park macro-TGA summary across the six levels", fontsize=14.2, y=.985)
fig.subplots_adjust(left=.055, right=.985, top=.85, bottom=.13, wspace=.24)
p3 = OUT / "tscan_summary.png"
fig.savefig(p3, dpi=110)
plt.close(fig)
print("[plot]", p3.relative_to(ROOT))

# ============================================================ numbers
print()
print("=" * 104)
print(f"  {'T':>5s} {'hot spot exp':>13s} {'OF':>8s} {'LBM':>8s} | "
      f"{'terminal exp':>13s} {'OF':>7s} {'LBM':>7s} | {'t50 exp':>8s} {'OF':>7s} {'LBM':>7s}")
for i, T in enumerate(Ts):
    print(f"  {T:5.0f} {hs_e[i]:13.1f} {hs_o[i]:8.1f} {hs_u[i]:8.1f} | "
          f"{ch_e[i]:13.3f} {ch_o[i]:7.3f} {ch_u[i]:7.3f} | "
          f"{t50_e[i]:8.0f} {t50_o[i]:7.0f} {t50_u[i]:7.0f}")
print()
print("  OF's centre peak / wall ratio is the number this scan places us against:")
for i, T in enumerate(Ts):
    print(f"    {T:.0f} K:  exp {hs_e[i] / hs_o[i]:6.3f}x OF   LBM {hs_u[i] / hs_o[i]:6.3f}x OF")
