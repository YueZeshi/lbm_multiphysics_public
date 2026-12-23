"""Check the LONG converging cone (z=200..350 mm, axial half-angle 7.78 deg).

Measures, on the solver's own voxel mask:
  * the contiguous open radius counted from the axis, z=180..350 mm,
  * the deviation from the design wall line r(z) = 24.5 - 0.136667*(z-200),
  * whether the cone slab overlaps the biomass band (solid > 1 would mean two
    zones claiming the same cell - the failure mode of the 1 m plate),
  * the axial extent of the slab.
Writes scripts/experiments/qz350_long_cone_mask.png.
"""
import logging
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CFG = os.environ.get("LBM_QZ_CFG", "configs/ax_qz350_ifc.yaml")
DX = 5e-4          # 由 config 覆盖
TAG = os.environ.get("LBM_QZ_TAG", "")
OUT = f"scripts/experiments/qz350_long_cone_mask{TAG}.png"


def r_open(col):
    blocked = np.nonzero(col > 0.0)[0]
    return (blocked[0] if blocked.size else len(col)) * DX * 1e3


def main():
    logging.disable(logging.CRITICAL)
    global DX
    cfg = load_config(CFG)
    cfg["basic"]["arch"] = "cpu"
    DX = float(cfg["spaceControl"]["DX"])
    for k in ("temperature", "radiation", "chemistry"):
        cfg["module"][k] = False
    cfg["basic"]["pyroMassSource"] = False
    cfg["basic"]["pyroMassSourceEnthalpy"] = False
    for k in ("thermalPropertiesFluid", "thermalPropertiesSolid",
              "radiationProperties", "chemicalProperties"):
        cfg.pop(k, None)
    for face in cfg["boundaryCondition"].values():
        for k in ("thermalFluid", "thermalSolid", "chemical"):
            face.pop(k, None)
    for k in ("thermal", "chemical"):
        cfg["initialCondition"].pop(k, None)

    runner = SimulationRunner(cfg, logging.getLogger("d"))
    runner.mode = "verify"; runner.restart_path = None
    runner._load_all(); lb = runner.lb
    runner._load_initial(); lb.init_simulation()
    solid = np.asarray(lb.solid.to_numpy())
    nr, nz = solid.shape
    print(f"grid {nr}x{nz}   r 0-{nr*DX*1e3:.1f}mm   z 0-{nz*DX*1e3:.1f}mm")
    print(f"solid range [{solid.min():.3f}, {solid.max():.3f}]  "
          f"(>1 means two zones overlap)")

    cone_rows = np.where(solid[:, :] > 0.99)[0]
    zc = np.where((solid > 0.99).any(axis=0))[0]
    print(f"cone cells (solid>0.99): {np.count_nonzero(solid > 0.99)}, "
          f"z span {zc.min()*DX*1e3:.1f}-{zc.max()*DX*1e3:.1f} mm")

    print("\n  z(mm)   design r_wall   measured r_open   delta")
    rows = []
    for z in range(190, 351, 10):
        j = min(int(z * 1e-3 / DX), nz - 1)
        ro = r_open(solid[:, j])
        rw = 24.5 - 0.136667 * (z - 200.0) if z >= 200 else 24.5
        rows.append((z, rw, ro))
        print(f"  {z:5d}   {rw:10.1f}     {ro:10.1f}    {ro-rw:+6.1f}")
    ros = np.array([r[2] for r in rows if r[0] >= 200])
    print(f"\nmin open radius over z>=200mm: {ros.min():.1f} mm  "
          f"({'OPEN' if ros.min() > 1.0 else 'BLOCKED'})")
    # every z row inside the cone band must actually carry wall cells; a hole in
    # the slab is the failure mode of a thin oblique plate under cell-centre voxels
    j_cone0, j_cone1 = zc.min(), zc.max()
    band = solid[:, j_cone0:j_cone1 + 1]
    empty = np.where(~(band > 0.0).any(axis=0))[0]
    print(f"rows in the cone z-band with no wall cell: {empty.size} "
          f"{[round((j_cone0 + e + 0.5) * DX * 1e3, 2) for e in empty[:8]]}")
    gaps = []
    for jj in range(j_cone0, j_cone1 + 1):
        col = np.nonzero(solid[:, jj] > 0.0)[0]
        if col.size and np.any(np.diff(col) > 1):
            gaps.append(round((jj + 0.5) * DX * 1e3, 2))
    print(f"rows whose wall is not contiguous in r: {len(gaps)} {gaps[:8]}")
    bed_top = int(195e-3 / DX)
    print(f"max solid in the bed row z=195mm: {solid[:, bed_top].max():.3f} "
          f"(cone must not reach here)")

    # ---- figure ----
    j0 = int(175e-3 / DX)
    zs = (np.arange(j0, nz) + 0.5) * DX * 1e3
    rs = (np.arange(nr) + 0.5) * DX * 1e3
    ext = [zs[0], zs[-1], 0, nr * DX * 1e3]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.imshow(solid[:, j0:], origin="lower", extent=ext, cmap="Greys",
              aspect="auto", vmin=0, vmax=1, interpolation="nearest")
    zz = np.linspace(200, 350, 200)
    ax.plot(zz, 24.5 - 0.136667 * (zz - 200), "c--", lw=1.2,
            label="design wall  r = 24.5 - 0.136667(z-200)   [7.782 deg]")
    zo = np.array([[r[0], r[2]] for r in rows if r[0] >= 196], dtype=float)
    ax.step(zo[:, 0], zo[:, 1], where="mid", color="lime", lw=1.6,
            label="measured open radius (from the axis)")
    ax.axhspan(0, 25, xmin=0, alpha=0)     # keep limits
    ax.axvline(182, color="orange", lw=0.8, ls=":")
    ax.axvline(195, color="orange", lw=0.8, ls=":")
    ax.text(183, 1.0, "bed", color="orange", fontsize=8)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(0, 25)
    ax.set_xlabel("z (mm)"); ax.set_ylabel("r (mm)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("LONG converging cone z=200-350mm (7.782 deg): solid mask "
                 "from the solver  |  black = wall, white = open channel",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT, dpi=140)
    print(f"\nsaved {OUT}")
    return 0 if ros.min() > 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
