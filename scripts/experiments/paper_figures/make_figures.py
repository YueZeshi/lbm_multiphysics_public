#!/usr/bin/env python3
"""Generate publication figures for the CF paper from REAL simulation data in the LBM repo.

Data sources (all produced by LBM runs, see tests/docs/experiments/*.md):
  - output_zuk_ax_879/ax_timeseries.csv        879 K macro-TGA (Park 25.4 mm sphere)
  - output_zuk_ax_688_full/ax_timeseries.csv   688 K macro-TGA
  - output_zuk_ax_879/fields_t*.npz            (r,z) field snapshots at 879 K
  - output_ax3d_matched/{ax,3d}_timeseries.csv thick-particle 2D-ax vs full-3D check
  - data/reference/park2010_yields.csv         Park 2010 experimental yields
Outputs PDF (vector) into ./figures/

LBM repo location: MUST be supplied via the LBM_REPO env var (no machine-specific
default is baked into this file):
  PowerShell: $env:LBM_REPO = "<your LBM checkout>"
  bash:       LBM_REPO=/home/me/lbm python make_figures.py
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Wedge

LBM = os.environ.get("LBM_REPO", "").strip()
if not LBM:
    sys.exit(
        "LBM_REPO is not set. Point it at your LBM_porousChem checkout, e.g.\n"
        "  PowerShell: $env:LBM_REPO = '<path to LBM_porousChem>'\n"
        "  bash:       LBM_REPO=<path to LBM_porousChem> python make_figures.py"
    )
if not os.path.isdir(LBM):
    sys.exit("LBM_REPO does not point at a directory: {!r}".format(LBM))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

# Case directories moved under runs/ in the current LBM layout; prefer the new
# location and fall back to the old one so both checkouts work.
RUNS = os.path.join(LBM, "runs") if os.path.isdir(os.path.join(LBM, "runs")) else LBM

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "figure.dpi": 150,
})

C_LBM = "#C8481E"      # warm accent (pyrolysis)
C_LBM2 = "#1F3B73"    # navy
C_REF = "#2E7D32"     # green for OF
C_EXP = "#8E44AD"     # purple for experiment
GRAY = "#555A60"


def load_ts(path):
    return np.genfromtxt(path, delimiter=",", names=True)


# ================================================================
# Fig 1: Solid mass fraction Y(t) at both furnace temperatures
# ================================================================
ts879 = load_ts(f"{RUNS}/output_zuk_ax_879/ax_timeseries.csv")
ts688 = load_ts(f"{RUNS}/output_zuk_ax_688_full/ax_timeseries.csv")

def solid_y(ts):
    m0 = ts["wood"][0] + ts["intermediate"][0] + ts["char"][0]
    return (ts["wood"] + ts["intermediate"] + ts["char"]) / m0

def crossing(t, y, target):
    for i in range(1, len(y)):
        if (y[i-1] >= target >= y[i]) or (y[i-1] <= target <= y[i]):
            if y[i] != y[i-1]:
                f = (target - y[i-1]) / (y[i] - y[i-1])
                return t[i-1] + f * (t[i] - t[i-1])
    return None

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
for ax, ts, tag, te_of, char_exp in [
    (axes[0], ts879, "879 K", 280.0, 0.17),
    (axes[1], ts688, "688 K", 591.0, 0.27),
]:
    y = solid_y(ts)
    ax.plot(ts["t"], y, color=C_LBM, lw=1.6, label="LBM (present)")
    ax.axvline(te_of, color=C_REF, ls="--", lw=1.2, label=f"OF $t_e$ = {te_of:.0f} s")
    ax.axhline(char_exp, color=C_EXP, ls=":", lw=1.2, label=f"Park exp. char = {char_exp}")
    te50 = crossing(ts["t"], y, 0.50)
    te90 = crossing(ts["t"], y, 0.90)
    if te50:
        ax.plot([te50], [0.5], "o", ms=5, mfc="none", mec=C_LBM, mew=1.4)
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("Solid mass fraction $Y(t)$ (–)")
    ax.set_title(f"Furnace {tag}")
    ax.set_xlim(0, ts["t"][-1])
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, loc="lower right" if tag == "879 K" else "upper right")
    print(f"{tag}: te_90={te90:.1f}s te_50={te50:.1f}s  final Y={y[-1]:.4f}")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_macro_yt.pdf")
plt.close(fig)

# ================================================================
# Fig 2: Center / surface solid temperature + conversion
# ================================================================
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
for ax, ts, tag, Twall in [
    (axes[0], ts879, "879 K", 879.0),
    (axes[1], ts688, "688 K", 688.0),
]:
    ax.plot(ts["t"], ts["TS_surface"], color=C_LBM, lw=1.5, label="$T_{s}$ surface")
    ax.plot(ts["t"], ts["TS_center"], color=C_LBM2, lw=1.5, label="$T_{s}$ center")
    ax.axhline(Twall, color=GRAY, ls="--", lw=1.0, label=f"furnace {Twall:.0f} K")
    ax2 = ax.twinx()
    ax2.plot(ts["t"], ts["conversion"], color=GRAY, lw=1.0, ls="-.", label="conv. $X$")
    ax2.set_ylabel("Conversion $X$ (–)", color=GRAY, fontsize=8.5)
    ax2.set_ylim(-0.05, 1.25)
    ax2.tick_params(colors=GRAY, labelsize=8)
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("Solid temperature $T_s$ (K)")
    ax.set_title(f"Furnace {tag}")
    ax.set_xlim(0, ts["t"][-1])
    ax.grid(alpha=0.25, lw=0.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, framealpha=0.92, edgecolor="none",
              fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_macro_heating.pdf")
plt.close(fig)

# ================================================================
# Fig 3: Final product yields vs Park 2010 experiment
# ================================================================
pk = np.genfromtxt(f"{LBM}/data/reference/park2010_yields.csv", delimiter=",", names=True)
# LBM zukrad final yields (output_zuk_ax/metrics.csv)
lbm = {879: dict(char=0.19648, tar=0.68549, gas=0.10351),
       688: dict(char=0.20739, tar=0.65491, gas=0.10813)}

fig = plt.figure(figsize=(7.0, 2.9))
gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.25], wspace=0.32)
# (a) char vs furnace temperature: Park curve + LBM points
ax = fig.add_subplot(gs[0])
ax.plot(pk["temp_k"], pk["char_mf"], "-o", color=C_EXP, ms=4, lw=1.4, label="Park exp. (char)")
ax.plot([688, 879], [lbm[688]["char"], lbm[879]["char"]], "s", color=C_LBM, ms=6,
        ls="none", label="LBM (present)")
ax.set_xticks([650, 700, 750, 800, 850])
ax.set_xlabel("Furnace temperature (K)")
ax.set_ylabel("Final char yield (–)")
ax.set_title("(a) Solid residue")
ax.grid(alpha=0.25, lw=0.5)
ax.legend(frameon=False, fontsize=7.5)
# (b) grouped bars char/tar/gas at both temperatures
ax = fig.add_subplot(gs[1])
groups = ["Char", "Tar", "Syngas"]
xg = np.arange(3)
w = 0.19
vals_lbm = {879: [lbm[879]["char"], lbm[879]["tar"], lbm[879]["gas"]],
            688: [lbm[688]["char"], lbm[688]["tar"], lbm[688]["gas"]]}
vals_exp = {879: [0.17, 0.35, 0.48], 688: [0.27, 0.49, 0.24]}
bar_colors = {879: (C_LBM, "#E0B3A5"), 688: ("#E8926F", "#D9C2E8")}
for i, Tw in enumerate([879, 688]):
    cl, ce = bar_colors[Tw]
    ax.bar(xg + (i - 1) * 2.2 * w, vals_lbm[Tw], w, color=cl, edgecolor="white",
           label=f"LBM {Tw} K")
    ax.bar(xg + (i - 1) * 2.2 * w + w, vals_exp[Tw], w, color=ce, edgecolor="white",
           label=f"Park exp. {Tw} K")
ax.set_xticks(xg)
ax.set_xticklabels(groups)
ax.set_ylabel("Final mass fraction (–)")
ax.set_title("(b) Product partition")
ax.set_ylim(0, 0.92)
ax.grid(axis="y", alpha=0.25, lw=0.5)
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_macro_yields.pdf")
plt.close(fig)

# ================================================================
# Fig 4: (r,z) field snapshots at 879 K
# ================================================================
snaps = [50, 150, 280, 400, 600]
fields = {}
for t in snaps:
    fields[t] = np.load(f"{RUNS}/output_zuk_ax_879/fields_t{t:03d}.npz")

rows = [("TS_K", "$T_s$ (K)", "inferno"),
        ("wood", "wood (kg m$^{-3}$)", "BuPu"),
        ("char", "char (kg m$^{-3}$)", "Greens")]
fig, axes = plt.subplots(3, 5, figsize=(9.8, 5.2), sharex=True, sharey=True)
dx = float(fields[snaps[0]]["dx"])
nz = fields[snaps[0]]["TS_K"].shape[1]
for r, (key, lab, cmap) in enumerate(rows):
    vmin = min(f[key].min() for f in fields.values())
    vmax = max(f[key].max() for f in fields.values())
    for c, t in enumerate(snaps):
        ax = axes[r, c]
        data = fields[t][key]
        ax.imshow(data.T, origin="lower", aspect="auto",
                  extent=[0, nz * dx * 1000, 0, data.shape[0] * dx * 1000],
                  cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_yticks([0, 10, 20])
        if r == 2:
            ax.set_xlabel("$z$ (mm)")
        if c == 0:
            ax.set_ylabel("$r$ (mm)")
        if r == 0:
            ax.set_title(f"$t$ = {t} s", fontsize=9)
    sm = ScalarMappable(norm=Normalize(vmin, vmax), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=list(axes[r, :]), fraction=0.035, pad=0.015)
    cb.set_label(lab, fontsize=8.5)
    cb.ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_macro_fields.pdf")
plt.close(fig)

# ================================================================
# Fig 5: Axisymmetric vs full-3D consistency (thick particle)
# ================================================================
# The ax-vs-3D check lives in its own case directory, outside the
# six-temperature campaign; skip the figure when that case is absent.
AX3D = os.path.join(RUNS, "output_ax3d_matched")
if not os.path.isdir(AX3D):
    print("skip fig_ax3d: runs/output_ax3d_matched is absent")
else:
    axd = load_ts(f"{AX3D}/ax_timeseries.csv")
    trd = load_ts(f"{AX3D}/3d_timeseries.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    ax.plot(axd["t"], axd["conversion"], color=C_LBM, lw=1.6, label="LBM\\_ax (2D axisym.)")
    ax.plot(trd["t"], trd["conversion"], color=C_LBM2, lw=1.6, ls="--", label="LBM3D (full 3D)")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("Conversion $X$ (–)")
    ax.set_title("(a) Wood conversion")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=7.5)
    ax = axes[1]
    ax.plot(axd["t"], axd["TS_center"], color=C_LBM, lw=1.6, label="ax, center")
    ax.plot(axd["t"], axd["TS_surface"], color=C_LBM, lw=1.0, ls=":", label="ax, surface")
    ax.plot(trd["t"], trd["TS_center"], color=C_LBM2, lw=1.6, ls="--", label="3D, center")
    ax.plot(trd["t"], trd["TS_surface"], color=C_LBM2, lw=1.0, ls="--", alpha=0.45, label="3D, surface")
    ax.axhline(873.0, color=GRAY, lw=0.9, ls="--")
    ax.annotate("furnace 873 K", xy=(44.5, 878), fontsize=7, color=GRAY, ha="right")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("$T_s$ (K)")
    ax.set_title("(b) Solid temperature (R = 3 mm, closed furnace)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=7)
    fig.text(0.5, 0.015, "independent axis-vs-3D parity test on identical CPU: 429 s (ax) vs 2971 s (3D), 6.9x (not this pyrolysis campaign)",
             ha="center", fontsize=7.0, color=GRAY)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(f"{OUT}/fig_ax3d.pdf")
    plt.close(fig)

print("done ->", OUT)
for f in sorted(os.listdir(OUT)):
    print("  ", f)

# ================================================================
# Fig P: Poiseuille validation (from run_poiseuille_benchmark.py output)
# ================================================================
pd = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "poiseuille_data.npz"))
H = 40.0  # N_WALL from the benchmark

def chan_prof(key):
    prof = pd[f"{key}__profile"]
    n = len(prof)
    i = np.arange(n, dtype=float)
    mid = (n - 1) / 2.0
    yn = (i - mid) / mid
    return yn, prof / prof.max()

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax = axes[0]
keys = [("2D_AB_BGK", C_LBM2, "o", "2D AB-BGK"),
        ("2D_AA_BGK", "#4C9BD6", "s", "2D AA-BGK"),
        ("2D_AB_MRT", C_REF, "^", "2D AB-MRT"),
        ("3D_plane", C_EXP, "v", "3D BGK")]
for key, c, m, lab in keys:
    yn, un = chan_prof(key)
    ax.plot(yn, un, m, ms=3.2, color=c, ls="none", label=lab)
yy = np.linspace(-1, 1, 200)
ax.plot(yy, 1 - yy**2, color=GRAY, lw=1.2, label="analytic")
ax.set_xlabel("$y/H_c$ (–)")
ax.set_ylabel("$u_x / U_{\\max}$ (–)")
ax.set_title("(a) Plane channel, $\\nu_{lu}=0.2$")
ax.grid(alpha=0.25, lw=0.5)
ax.legend(frameon=False, fontsize=7)

ax = axes[1]
prof = pd["ax_pipe__profile"]
cent = pd["ax_pipe__centers"]
U_max = prof.max()
R_eff = np.sqrt(U_max * 4 * 0.2 / 2e-5)   # from U_max = F R^2/(4 nu)
ax.plot(cent / 40.0, prof / U_max, "o", ms=3.4, color=C_LBM, ls="none", label="ax pipe (present)")
ax.plot(cent / R_eff, 1 - (cent / R_eff) ** 2, color=GRAY, lw=1.2,
        label=f"$R_{{\\rm eff}}$ = {R_eff:.2f} lu")
ax.set_xlabel("$r / n_r$ (–)")
ax.set_ylabel("$u_z / U_{\\max}$ (–)")
ax.set_title("(b) Axisymmetric pipe")
ax.grid(alpha=0.25, lw=0.5)
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_poiseuille_new.pdf")
plt.close(fig)
print("poiseuille figure done")

# ================================================================
# Fig 0: Schematic of the axisymmetric macro-TGA domain
# ================================================================
# SUPERSEDED (2026-10-30): the rendered schematic is now produced by
#   figscripts/fig_schematic.py
# from the actual case files (53 x 300 mm mesh, 25.4 mm particle at z = 150 mm,
# mean-temperature radiation closure, model-3 kinetics).  The old block below
# drew a different geometry (54 mm radial extent, band-radiation shell) and
# would silently overwrite the current figure, so it is kept only as a guard.
raise SystemExit(
    "fig_schematic.pdf is generated by figscripts/fig_schematic.py; "
    "make_figures.py no longer draws it."
)
