"""ax_openz_ab_figure.py -- side-by-side figure for the openZScalarBC A/B.

Top row   : TF (gas temperature) over the outlet half of the tube, both arms,
            ONE shared colour scale so the cold sink cannot hide behind a
            per-panel rescale.
Bottom    : the export account -- cumulative outlet flux vs the peak S-field
            inventory, plus the inventory/closure curves.

Reads the two runs' sampling CSVs and their final checkpoints.  dr == dz in
every panel (one spaceControl.DX drives both axes on ax), so the map panels use
aspect='equal' and axis limits from the CELL COUNTS.

Usage
-----
    python scripts/experiments/ax_openz_ab_figure.py \
        --off-dir ckpt_ax_bgk_fields    --off-sampling sampling_ax_bgk_fields \
        --off-config configs/park_open_paper_ax_bgk_fields.yaml \
        --on-dir  ckpt_ax_bgk_openz     --on-sampling  sampling_ax_bgk_openz \
        --on-config  configs/park_open_paper_ax_bgk_openz.yaml \
        --out data/benchmark/park_open_paper_ax_bgk/figures/fig_openz_ab.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_series(path: Path, col: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Runner CSV -> (t, values of data column ``col``); skips the '#' metadata
    header.  ``col=2`` is the runner's own cumulative column, which is used for
    the export ledger rather than a re-integrated flux (a re-integration agrees
    with it to 5e-16 here, but reading the column cannot drift at all)."""
    t, y = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("t (s)"):
            continue
        parts = line.split(",")
        if len(parts) <= col:
            continue
        try:
            t.append(float(parts[0]))
            y.append(float(parts[col]))
        except ValueError:
            continue
    return np.asarray(t), np.asarray(y)


def tf_phys(ckpt: Path, config: Path) -> tuple[np.ndarray, float]:
    with config.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    lo, hi = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]
    with np.load(ckpt, allow_pickle=True) as d:
        tf = np.asarray(d["TF_S"], dtype=np.float64)
    return lo + tf * (hi - lo), float(cfg["spaceControl"]["DX"])


def main() -> int:
    ap = argparse.ArgumentParser()
    for side in ("off", "on"):
        ap.add_argument(f"--{side}-dir", required=True)
        ap.add_argument(f"--{side}-sampling", required=True)
        ap.add_argument(f"--{side}-config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    off_dir, on_dir = Path(args.off_dir), Path(args.on_dir)
    off_ck = sorted(off_dir.glob("*.npz"))[-1]
    on_ck = sorted(on_dir.glob("*.npz"))[-1]
    off_cfg, on_cfg = Path(args.off_config), Path(args.on_config)

    T_off, dx = tf_phys(off_ck, off_cfg)
    T_on, _ = tf_phys(on_ck, on_cfg)
    if T_off.shape != T_on.shape:
        print(f"grid mismatch: {T_off.shape} vs {T_on.shape}")
        return 2

    nz = T_off.shape[1]
    nr = T_off.shape[0]
    z0 = int(nz * 0.55)                       # outlet half only; the particle
    # sits at the middle and is not what this figure is about.  The array is
    # (nr, nz), so the axial crop is axis 1.

    vmin = min(T_off[:, z0:].min(), T_on[:, z0:].min())
    vmax = 879.0

    fig = plt.figure(figsize=(13.0, 12.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.05, 0.95],
                          hspace=0.42, wspace=0.24)
    axes = [[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
            [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
            [fig.add_subplot(gs[2, :]), None]]

    for ax, field, title in (
            (axes[0][0], T_off, "openZScalarBC OFF  (config default)"),
            (axes[0][1], T_on, "openZScalarBC ON")):
        sub = field[:, z0:]
        im = ax.imshow(sub.T, origin="lower", aspect="equal", cmap="inferno",
                       vmin=vmin, vmax=vmax,
                       extent=[z0 * dx * 1e3, nz * dx * 1e3, 0,
                               nr * dx * 1e3])
        ax.set_title(f"TF at t = final   |   {title}", fontsize=10)
        ax.set_xlabel("z [mm]")
        ax.set_ylabel("r [mm]")
        cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
        cb.set_label("TF [K]")
        ax.text(0.02, 0.06, f"min {sub.min():.1f} K", transform=ax.transAxes,
                color="w", fontsize=9,
                bbox=dict(facecolor="black", alpha=0.55, pad=2))

    # The cold sink is a ONE-CELL-WIDE band at z=L: a map can hide it behind a
    # saturated panel, so the axial profile is the panel that actually carries
    # the reading.  Radial mean over the column, both arms, one y scale.
    z_mm = (np.arange(nz) + 0.5) * dx * 1e3
    axes[1][0].plot(z_mm, T_off.mean(axis=0), color="tab:orange", lw=2,
                    label="openZ OFF, radial mean")
    axes[1][0].plot(z_mm, T_on.mean(axis=0), color="tab:cyan", lw=2,
                    label="openZ ON, radial mean")
    axes[1][0].axhline(879.0, color="k", ls="--", lw=1,
                       label="furnace 879 K")
    axes[1][0].set_title("TF axial profile: the cold sink is one column wide",
                         fontsize=10)
    axes[1][0].set_xlabel("z [mm]")
    axes[1][0].set_ylabel("TF [K]")
    axes[1][0].set_xlim(z_mm[0], z_mm[-1])
    axes[1][0].legend(fontsize=8)

    for side, label, colour in (("off", "OFF", "tab:orange"),
                                ("on", "ON", "tab:cyan")):
        d = Path(getattr(args, f"{side}_sampling"))
        t_cum, cum = read_series(d / "syngas_outlet_outlet_flux.csv", col=2)
        _, inv = read_series(d / "syngas_S_global_integral.csv")
        axes[1][1].plot(t_cum, cum, color=colour, lw=2,
                        label=f"export ledger, {label}")
        axes[1][1].plot(t_cum[:len(inv)], inv[:len(cum)], color=colour, lw=1.2,
                        ls="--", label=f"S-field inventory, {label}")
        axes[2][0].plot(t_cum[:len(inv)], inv / inv.max(), color=colour, lw=2,
                        label=f"syngas inventory, {label}")
        _, wood = read_series(d / "wood_S_global_integral.csv")
        _, char = read_series(d / "char_S_global_integral.csv")
        _, inter = read_series(d / "intermediate_S_global_integral.csv")
        axes[2][0].plot(t_cum[:len(wood)], (wood + char + inter) / wood[0],
                        color=colour, lw=1.2, ls=":",
                        label=f"Y_solid, {label}")

    axes[1][1].set_title("syngas: cumulative outlet export vs peak inventory",
                         fontsize=10)
    axes[1][1].set_xlabel("t [s]")
    axes[1][1].set_ylabel("mass [kg/m3-cell] (normalised units)")
    axes[1][1].legend(fontsize=8)

    axes[2][0].set_title("normalised syngas inventory and solid yield "
                         "(the arms agree -- the defect is in the OUTLET "
                         "readout, not the chemistry)", fontsize=10)
    axes[2][0].set_xlabel("t [s]")
    axes[2][0].set_ylabel("normalised")
    axes[2][0].legend(fontsize=8, ncol=2)

    fig.suptitle("ax BGK 879 K: the outlet cold sink and the unrepaired "
                 "species export account", fontsize=12)
    # explicit adjust, not tight_layout: the two map panels carry colorbars
    # created outside the gridspec, which tight_layout cannot lay out.
    fig.subplots_adjust(left=0.07, right=0.93, top=0.955, bottom=0.06)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    print(f"  TF min  OFF={T_off.min():.4f} K   ON={T_on.min():.4f} K")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
