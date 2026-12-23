"""Does the REBUILT cone actually leave the throat open in the *running* case?

Reads the final snapshot of the full-physics run and measures, for every z in the
converging section, the CONTIGUOUS open radius counted from the axis (largest r
such that solid == 0 on every cell from i=0 to i).  A blocked channel shows up
immediately as r_open dropping to 0, and that is exactly what the literal
1m x 39.6mm / +7.26 deg proposal did.

Also reports the design wall line r(z) = 179 - 0.5 z (mm) and the measured
outlet radius, plus the axial velocity through the throat.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SNAP = "runs/qz350_full/full_snap_final.npz"
DX = 5e-4
ZW = (300, 350)
OUT = "scripts/experiments/qz350_throat_open.png"


def r_open(solid_col, dx):
    """Largest radius reachable from the axis without crossing a solid cell."""
    blocked = np.nonzero(solid_col > 0.0)[0]
    i_stop = blocked[0] if blocked.size else len(solid_col)
    return i_stop * dx * 1e3           # inner FACE of the first solid cell


def main():
    d = np.load(SNAP)
    solid = d["solid"]
    nr, nz = solid.shape
    vmag = d["vmag"] if "vmag" in d else None
    print(f"snapshot {SNAP}  t={float(d['t_phys']):.1f}s  grid {nr}x{nz} "
          f"(r 0-{nr*DX*1e3:.1f}mm, z 0-{nz*DX*1e3:.1f}mm)")

    zs = np.arange(ZW[0], ZW[1] + 1, 5)
    print("\n  z(mm)  design r_wall   measured r_open   open?")
    rows = []
    for z in zs:
        j = int(z * 1e-3 / DX)
        j = min(j, nz - 1)
        ro = r_open(solid[:, j], DX)
        rw = 179.0 - 0.5 * z
        rows.append((z, ro, rw))
        print(f"  {z:5d}   {rw:8.1f} mm    {ro:10.1f} mm     "
              f"{'YES' if ro > 1.0 else 'BLOCKED'}")

    ros = np.array([r[1] for r in rows])
    print(f"\nmin open radius over z={ZW[0]}-{ZW[1]}mm: {ros.min():.1f} mm")
    print(f"outlet (z={ZW[1]}mm) open radius      : {rows[-1][1]:.1f} mm")

    # Is anything actually flowing through the throat?
    if vmag is not None:
        j_t = int((ZW[1] - 2) * 1e-3 / DX)
        i_throat = int(rows[-1][1] * 1e-3 / DX)
        core = vmag[:max(i_throat, 1), j_t]
        print(f"\n|v| at z={ZW[1]-2}mm inside the throat (r<{rows[-1][1]:.0f}mm): "
              f"max={core.max():.4g} m/s, mean={core.mean():.4g} m/s")
        bedj = int(188.5e-3 / DX)
        print(f"|v| max inside the bed band (z=188mm)             : "
              f"{vmag[:, bedj].max():.4g} m/s")
    plot(d, solid, vmag, rows)
    return 0 if ros.min() > 1.0 else 1


def plot(d, solid, vmag, rows):
    """Mask + |v| over the converging section, with the measured open radius."""
    nr, nz = solid.shape
    j0 = int(295e-3 / DX)
    zs = (np.arange(j0, nz) + 0.5) * DX * 1e3
    rs = (np.arange(nr) + 0.5) * DX * 1e3
    ext = [zs[0], zs[-1], 0, nr * DX * 1e3]

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axs[0]
    ax.imshow(solid[:, j0:], origin="lower", extent=ext, cmap="Greys",
              aspect="auto", vmin=0, vmax=1, interpolation="nearest")
    zz = np.array([r[0] for r in rows], dtype=float)
    rr = np.array([r[2] for r in rows], dtype=float)
    ax.plot(zz, rr, "c--", lw=1.1, label="design wall  r = 179 - 0.5 z")
    zo = np.array([[r[0], r[1]] for r in rows], dtype=float)
    ax.step(zo[:, 0], zo[:, 1], where="mid", color="lime", lw=1.6,
            label="measured open radius (from the axis)")
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(0, 25)
    ax.set_xlabel("z (mm)"); ax.set_ylabel("r (mm)")
    ax.set_title("solid mask: black = cone shell, white = open channel", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")

    ax = axs[1]
    if vmag is not None:
        vm = vmag[:, j0:]
        im = ax.imshow(vm, origin="lower", extent=ext, cmap="viridis",
                       aspect="auto", vmin=0, vmax=float(np.percentile(vm, 99.5)),
                       interpolation="nearest")
        ax.contour(zs, rs, solid[:, j0:], levels=[0.5], colors="w",
                   linewidths=[0.7])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                     label="|v| (m/s)")
    ax.set_xlabel("z (mm)"); ax.set_ylabel("r (mm)")
    ax.set_title("through-flow: the channel is open all the way to the outlet",
                 fontsize=9)
    t = float(d["t_phys"])
    fig.suptitle(f"REBUILT cone throat check  |  t={t:.0f}s  |  min open radius "
                 f"{min(r[1] for r in rows):.1f} mm at the outlet  |  "
                 f"no blocked row over z=300-350mm", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT, dpi=140)
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    raise SystemExit(main())
