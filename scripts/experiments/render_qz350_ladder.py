"""Render the qz350 full-physics ladder from the npz snapshots written by
``run_qz350_full.py`` (LBM_QZ_SNAP>0).

Two products:
  qz350_ladder.png   -- one panel per physical stage:
                        flow |v| / TF / TS / wood / char / tar / syngas
                        (TF,TS and species from the *full* run)
  qz350_timeseries.png -- radial profiles at the biomass band mid-height
                        (z=188.5 mm) for every snapshot: TS(r) and wood(r),
                        i.e. the radial heating front and the charring front.

Usage: python scripts/experiments/render_qz350_ladder.py
"""
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SNAPDIR = os.path.join("runs", "qz350_full")
DX = 5e-4
T_REF, T_SCALE = 300.0, 1000.0     # config Trange [300,1300]
ZBED = 188.5                        # biomass band mid-height (mm)


def load(mode, which="snap_final"):
    p = os.path.join(SNAPDIR, f"{mode}_{which}.npz")
    return np.load(p) if os.path.exists(p) else None


def spec(d, name):
    k = f"sp_{name}"
    return d[k].astype(np.float64) if k in d else None


first = None
for m in ("flow", "heat", "full"):
    d = load(m)
    if d is not None:
        first = d
        break
if first is None:
    raise SystemExit(f"no snapshots in {SNAPDIR} -- run run_qz350_full.py with LBM_QZ_SNAP")

solid = first["solid"].astype(np.float64)
nr, nz = solid.shape
ext = [0, nz * DX * 1e3, 0, nr * DX * 1e3]
print(f"grid nr={nr} nz={nz}  z[{ext[1]:.0f}]mm r[{ext[3]:.0f}]mm")


def show(ax, arr, title, cmap, vmin=None, vmax=None, mask=True, log=False):
    if log:
        from matplotlib.colors import LogNorm
        pos = arr[np.isfinite(arr) & (arr > 0)]
        lo = float(np.percentile(pos, 2.0)) if pos.size else 1e-6
        hi = float(np.percentile(pos, 99.9)) if pos.size else 1.0
        im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap, aspect="auto",
                       norm=LogNorm(vmin=lo, vmax=hi), interpolation="nearest")
    else:
        im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap, aspect="auto",
                       vmin=vmin, vmax=vmax, interpolation="nearest")
    if mask:
        ax.contour(np.linspace(0, ext[1], nz), np.linspace(0, ext[3], nr),
                   solid, levels=[0.05, 0.5], colors="k",
                   linewidths=[0.35, 0.55])
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("z (mm)", fontsize=8)
    ax.set_ylabel("r (mm)", fontsize=8)
    ax.set_xticks(np.arange(0, ext[1] + 1, 100))
    ax.set_yticks(np.arange(0, ext[3] + 1, 5))
    ax.tick_params(labelsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)


# ---------------------------------------------------------------- ladder ----
flow = load("flow")
heat = load("heat")
full = load("full")
center = full if full is not None else (heat if heat is not None else flow)

panels = []
if flow is not None:
    panels.append(("|v| (m/s)", flow["vmag"].astype(np.float64), "viridis", None, None, True))
elif "vmag" in center:
    panels.append(("|v| (m/s)", center["vmag"].astype(np.float64), "viridis", None, None, True))
# Common temperature scale for TF and TS so the two panels are comparable, and
# adaptive to whatever wall temperature the run used (demo runs may use 1000 K).
tfields = {}
for nm in ("TF", "TS"):
    if nm in center:
        tfields[nm] = T_REF + center[nm].astype(np.float64) * T_SCALE
tvmax = max([a.max() for a in tfields.values()], default=900.0)
tvmax = float(np.ceil(tvmax / 100.0) * 100.0)
for nm in ("TF", "TS"):
    if nm in tfields:
        panels.append((f"{nm} (K)", tfields[nm], "inferno", 300, tvmax, False))
for nm, cm in (("wood", "YlOrBr"), ("intermediate", "Oranges"),
               ("char", "Greys"), ("tar", "PuBu"), ("syngas", "PuBuGn")):
    a = spec(center, nm)
    if a is not None and a.max() > 0:
        panels.append((f"{nm} (kg/m$^3$)", a, cm, 0, None, False))

n = len(panels)
ncol = 3
nrow = (n + ncol - 1) // ncol
fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.0 * nrow))
axes = np.atleast_1d(axes).ravel()
for ax, (title, arr, cm, lo, hi, lg) in zip(axes, panels):
    show(ax, arr, f"{title}   max={arr.max():.3g}", cm, lo, hi, log=lg)
for ax in axes[n:]:
    ax.axis("off")

tf = float(center["t_phys"]) if "t_phys" in center else 0.0
stage = "flow+temp+radiation+chemistry/pyrolysis" if full is not None else (
    "flow+temp+radiation" if heat is not None else "flow only")
fig.suptitle(f"qz350 ladder: flow -> thermal -> radiation -> chemistry -> pyrolysis"
             f"   |   {stage}   t={tf:.1f}s   wall=ambient (see title of run)",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = "scripts/experiments/qz350_ladder.png"
fig.savefig(out, dpi=140)
print("saved", out, f"({n} panels)")

# ------------------------------------------------------------ time series ---
m = "full" if full is not None else "heat"
snaps = sorted(glob.glob(os.path.join(SNAPDIR, f"{m}_snap_*.npz")))
if not snaps:
    raise SystemExit("no time snapshots")
print(f"time series from {len(snaps)} snapshots of '{m}'")

jb = int(ZBED * 1e-3 / DX)
r = (np.arange(nr) + 0.5) * DX * 1e3
w0 = None
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
cmap = plt.get_cmap("viridis")

for i, p in enumerate(snaps):
    d = np.load(p)
    t = float(d["t_phys"])
    col = cmap(i / max(len(snaps) - 1, 1))
    if "TS" in d:
        axs[0].plot(r, T_REF + d["TS"][:, jb].astype(np.float64) * T_SCALE,
                    color=col, lw=1.2, label=f"{t:.1f}s")
    if "TF" in d:
        axs[1].plot(r, T_REF + d["TF"][:, jb].astype(np.float64) * T_SCALE,
                    color=col, lw=1.2)
    w = spec(d, "wood")
    if w is not None:
        axs[2].plot(r, w[:, jb], color=col, lw=1.2)
        if w0 is None:
            w0 = w.copy()

for ax, ttl in zip(axs, ["$T_S$ at z=188.5mm (radial heating front)",
                         "$T_F$ at z=188.5mm",
                         "wood at z=188.5mm (charring front)"]):
    ax.set_title(ttl, fontsize=9)
    ax.set_xlabel("r (mm)", fontsize=8)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("K", fontsize=8)
axs[2].set_ylabel("kg/m$^3$", fontsize=8)
axs[0].legend(fontsize=6, ncol=2, loc="lower left")
axs[0].axvline(r[-2], color="r", ls="--", lw=0.8)
fig.suptitle("radial front propagation (dashed = tube wall, r=24.5mm)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out2 = "scripts/experiments/qz350_timeseries.png"
fig.savefig(out2, dpi=140)
print("saved", out2)

# ------------------------------------------------- conversion vs time ------
names = ("wood", "intermediate", "char", "tar", "syngas")
series = {n: ([], []) for n in names}
from_dx = DX ** 3                      # cell volume weight (m^3) for a total mass
for p in snaps:
    d = np.load(p)
    t = float(d["t_phys"])
    for n in names:
        a = spec(d, n)
        if a is None:
            continue
        series[n][0].append(t)
        series[n][1].append(float(a.sum()) * from_dx)

w = series["wood"][1]
w0 = w[0] if w else float("nan")
w_end = w[-1] / w0 * 100.0 if w else float("nan")

fig, ax = plt.subplots(figsize=(6.8, 4.2))
for n, col, ls in (("wood", "#8c510a", "-"), ("intermediate", "#dfc27d", "--"),
                   ("char", "#252525", "-"), ("tar", "#2166ac", "-"),
                   ("syngas", "#1b7837", "-")):
    if series[n][0]:
        pct = [v / w0 * 100.0 for v in series[n][1]]
        ax.plot(series[n][0], pct, ls, color=col, lw=1.7, label=n)
ax.set_yscale("log")
ax.set_xlabel("t (s)")
ax.set_ylabel("mass, % of the initial wood inventory")
ax.set_title(f"pyrolysis conversion (log) | wood remaining = {w_end:.1f}% at "
             f"t={tf:.0f}s")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
out3 = "scripts/experiments/qz350_conversion.png"
fig.savefig(out3, dpi=140)
print("saved", out3, f"  wood remaining {w_end:.1f}%")

# ------------------------------------------------------------------ zoom ----
# The interesting physics (bed band z 182-195, converging cone z 306-350) sits in
# the last third of a 350 mm tube; the full-domain view compresses it to a stripe.
j0, j1 = int(150e-3 / DX), nz
ext_z = [j0 * DX * 1e3, j1 * DX * 1e3, 0, nr * DX * 1e3]
zs = np.linspace(j0 * DX * 1e3, j1 * DX * 1e3, j1 - j0)
rs = np.linspace(0, nr * DX * 1e3, nr)

zp = []
if "vmag" in center:
    zp.append(("|v| (m/s)", center["vmag"].astype(np.float64)[:, j0:], "viridis", None))
for nm in ("TF", "TS"):
    if nm in tfields:
        zp.append((f"{nm} (K)", tfields[nm][:, j0:], "inferno", (300, tvmax)))
for nm, cm in (("wood", "YlOrBr"), ("char", "Greys"), ("tar", "PuBu")):
    a = spec(center, nm)
    if a is not None and a.max() > 0:
        zp.append((f"{nm} (kg/m$^3$)", a[:, j0:], cm, None))

fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.4))
axes = axes.ravel()
for ax, (title, arr, cm, lim) in zip(axes, zp):
    im = ax.imshow(arr, origin="lower", extent=ext_z, cmap=cm, aspect="auto",
                   vmin=None if lim is None else lim[0],
                   vmax=None if lim is None else lim[1],
                   interpolation="nearest")
    ax.contour(zs, rs, solid[:, j0:], levels=[0.05, 0.5], colors="k",
               linewidths=[0.4, 0.7])
    ax.set_title(f"{title}  max={arr.max():.3g}", fontsize=9)
    ax.set_xlabel("z (mm)", fontsize=8); ax.set_ylabel("r (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)
for ax in axes[len(zp):]:
    ax.axis("off")
fig.suptitle(f"zoom z=150..350mm  t={tf:.1f}s   (bed 182-195, converging cone ~306-350)",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out4 = "scripts/experiments/qz350_zoom.png"
fig.savefig(out4, dpi=140)
print("saved", out4, f"({len(zp)} panels)")
