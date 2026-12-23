"""Grid-refinement check for the qz350 case: DX=0.5mm vs DX=0.25mm at t=5 s.

Left  : gas temperature along r at z=100mm (the wall-driven heating front).
Middle: solid temperature across the biomass band at z=188.5mm -- this is the
        reaction surface, and it is the ONE quantity where the coarse grid is
        systematically cool (the outer cell is 488 K instead of 528 K).
Right : the throat opening measured from each mask (design vs rasterised).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASES = (
    ("coarse DX=0.5mm (49x700)", 5e-4, "runs/qz350_c5/full_snap_final.npz", "tab:blue"),
    ("fine   DX=0.25mm (97x1400)", 2.5e-4, "runs/qz350_dx025/full_snap_0020000.npz",
     "tab:red"),
)

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.2))

# ---- TF along r ----
for lab, dx, p, c in CASES:
    d = np.load(p)
    TF = 300.0 + d["TF"] * 1000.0
    j = int(100e-3 / dx)
    r = (np.arange(TF.shape[0]) + 0.5) * dx * 1e3
    a1.plot(r, TF[:, j], "-o", ms=2.5, lw=1.4, color=c, label=lab)
a1.set_xlabel("r (mm)"); a1.set_ylabel("TF (K)")
a1.set_title("gas T across the tube at z=100 mm, t=5 s", fontsize=9)
a1.legend(fontsize=7); a1.grid(alpha=0.3)

# ---- TS across the biomass band ----
for lab, dx, p, c in CASES:
    d = np.load(p)
    TS = 300.0 + d["TS"] * 1000.0
    j = int(188.5e-3 / dx)
    r = (np.arange(TS.shape[0]) + 0.5) * dx * 1e3
    a2.plot(r, TS[:, j], "-o", ms=3, lw=1.5, color=c, label=lab)
a2.axvspan(23.5, 24.5, color="0.85", alpha=0.6, lw=0)
a2.text(23.55, 320, "outer\ngas cell", fontsize=7, ha="center")
a2.set_xlim(18, 24.6)
a2.set_xlabel("r (mm)"); a2.set_ylabel("TS (K)")
a2.set_title("solid T across the biomass band, z=188.5 mm, t=5 s", fontsize=9)
a2.legend(fontsize=7); a2.grid(alpha=0.3)

# ---- throat opening from the mask ----
def open_r(solid, dx):
    z = (np.arange(solid.shape[1]) + 0.5) * dx * 1e3
    out = []
    for j in range(solid.shape[1]):
        idx = np.nonzero(solid[:, j] > 0.0)[0]
        out.append((idx[0] if idx.size else solid.shape[0]) * dx * 1e3)
    return z, np.array(out)

for lab, dx, p, c in CASES:
    d = np.load(p)
    z, ro = open_r(d["solid"], dx)
    m = z > 196
    a3.plot(z[m], ro[m], lw=1.3, color=c, label=lab)
zz = np.linspace(200, 350, 200)
a3.plot(zz, 24.5 - 0.136667 * (zz - 200), "k--", lw=1.1, label="design wall line")
a3.set_xlim(196, 350); a3.set_ylim(0, 25)
a3.set_xlabel("z (mm)"); a3.set_ylabel("open radius from the axis (mm)")
a3.set_title("cone opening: rasterisation of the same wall line", fontsize=9)
a3.legend(fontsize=7); a3.grid(alpha=0.3)

fig.suptitle("qz350 grid refinement: bulk fields are converged, the reaction "
             "surface is not (coarse is ~40 K cool)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = "scripts/experiments/qz350_grid_refine.png"
fig.savefig(out, dpi=140)
print("saved", out)
