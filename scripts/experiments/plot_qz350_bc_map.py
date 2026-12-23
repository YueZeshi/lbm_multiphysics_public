"""Draw the thermal boundary-condition map of the qz350 case and the TF ghost.

Two panels, both from the *solver's own* final fields:
  left  - solid mask + the four faces with their TF/TS BC type and value;
  right - TF shown only where the gas actually exists (solid < 1); the cone cells
          are blanked, and their stored TF values are printed as a table, because
          the solver transports TF in ALL cells ("TF (fluid, all cells)") so a
          solid=1 cell still carries a phantom gas temperature.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

SRC = os.environ.get("LBM_QZ_SNAP", "runs/qz350_full/full_snap_final.npz")
OUT = os.environ.get("LBM_QZ_OUT", "scripts/experiments/qz350_bc_map.png")
DX = 5e-4

d = np.load(SRC)
solid = d["solid"]
TF = 300.0 + d["TF"] * 1000.0
TS = 300.0 + d["TS"] * 1000.0
nr, nz = solid.shape
zm, rm = nz * DX * 1e3, nr * DX * 1e3
ext = [0, zm, 0, rm]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.5, 4.6))

# ---------------------------------------------------------------- panel 1 ----
a1.imshow(solid, origin="lower", extent=ext, cmap="Greys", aspect="auto",
          vmin=0, vmax=1, interpolation="nearest")
a1.set_xlim(0, zm); a1.set_ylim(0, rm)
a1.set_title("solid mask + thermal BC per face", fontsize=10)
a1.set_xlabel("z (mm)"); a1.set_ylabel("r (mm)")

box = dict(boxstyle="round,pad=0.28", fc="white", ec="k", lw=0.8, alpha=0.92)
a1.annotate("left  (axis r=0)\nTF zeroGradient\nTS zeroGradient",
            xy=(2, rm / 2), xytext=(34, rm * 0.72), fontsize=8, bbox=box,
            arrowprops=dict(arrowstyle="->", lw=0.9))
a1.annotate("right (wall r=R)\nTF fixedValue 800 K  <-- the only gas Dirichlet\n"
            "TS none (solid never touches the wall)",
            xy=(zm * 0.98, rm - 0.3), xytext=(238, rm * 0.10), fontsize=8, bbox=box,
            arrowprops=dict(arrowstyle="->", lw=0.9))
a1.annotate("down (inlet z=0)\nTF fixedValue 300 K, v=1 mm/s",
            xy=(2, 1.0), xytext=(30, rm * 0.42), fontsize=8, bbox=box,
            arrowprops=dict(arrowstyle="->", lw=0.9))
a1.annotate("up (outlet z=350)\nTF zeroGradient\nTS zeroGradient (adiabatic)",
            xy=(zm - 1, rm * 0.30), xytext=(188, rm * 0.55), fontsize=8, bbox=box,
            arrowprops=dict(arrowstyle="->", lw=0.9))
a1.add_patch(Rectangle((0, 0), zm, rm, fill=False, ec="tab:blue", lw=1.0))
a1.contour(np.linspace(0, zm, nz), np.linspace(0, rm, nr), solid,
           levels=[0.99], colors="tab:red", linewidths=0.8)

# ---------------------------------------------------------------- panel 2 ----
gas = np.where(solid < 0.999, TF, np.nan)
im = a2.imshow(gas, origin="lower", extent=ext, cmap="inferno", aspect="auto",
               vmin=300, vmax=float(np.nanmax(TF)), interpolation="nearest")
a2.contour(np.linspace(0, zm, nz), np.linspace(0, rm, nr), solid,
           levels=[0.5], colors="w", linewidths=0.6)
a2.set_xlim(0, zm); a2.set_ylim(0, rm)
a2.set_title("TF where gas exists (solid<1); cone blanked -> no gas, no gas T",
             fontsize=10)
a2.set_xlabel("z (mm)"); a2.set_ylabel("r (mm)")
plt.colorbar(im, ax=a2, fraction=0.035, pad=0.02).set_label("TF (K)", fontsize=8)

# phantom TF inside the cone, printed on the panel
lines = ["stored TF inside the cone (phantom):"]
for z in (215, 265, 315):
    j = int(z * 1e-3 / DX)
    idx = np.nonzero(solid[:, j] > 0.99)[0]
    if idx.size:
        lines.append(f"  z={z}mm r={(idx.min()+0.5)*DX*1e3:.1f}-"
                     f"{(idx.max()+0.5)*DX*1e3:.1f}mm  TF={TF[idx, j].mean():.0f}K "
                     f"TS={TS[idx, j].mean():.0f}K")
a2.text(0.985, 0.03, "\n".join(lines), transform=a2.transAxes, fontsize=7.5,
        ha="right", va="bottom", bbox=box, family="monospace")

fig.suptitle("qz350 thermal BC map  |  gas temperature lives on every cell, "
             "including solid=1 (see the printed phantom values)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT, dpi=140)
print(f"saved {OUT}")
