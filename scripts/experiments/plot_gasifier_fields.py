"""plot_gasifier_fields.py -- field maps of the LBM2D biomass-gasification leg.

Same two rules as the ax sibling (``plot_ax_pyro_fields.py``):

* **dr == dz, drawn as such.**  One ``spaceControl.DX`` drives both axes here
  too, so every panel is ``aspect='equal'`` and the axis limits come from the
  cell counts (``nx*dx``, ``ny*dx``), not from the nominal ``geometry``.
* **One colour scale per row** across the time series.

What this case is meant to show: the oxidation front.  Row 6 is the conversion
``X = 1 - wood/wood0`` inside the bed, which is the quantity a gasifier study
actually reports.

Usage
-----
    python scripts/experiments/plot_gasifier_fields.py \
        --ckpt-dir ckpt_2d_gasifier \
        --config   configs/studies/biomass_gasifier_2d.yaml \
        --out      _tmp/gasifier_viz/fields.png
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

ROWS = (
    ("wood", "specie_wood_S", "wood  (kg/m3)", "magma"),
    ("ash", "specie_ash_S", "ash  (kg/m3)", "magma"),
    ("O2", "specie_O2_S", "O2  (kg/m3)", "viridis"),
    ("CO", "specie_CO_S", "CO  (kg/m3)", "inferno"),
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt-dir", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ruamel.yaml import YAML

    cfg = YAML(typ="safe").load(args.config.read_text(encoding="utf-8"))
    dx = float(cfg["spaceControl"]["DX"])
    lo, hi = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]

    paths = sorted(args.ckpt_dir.glob("step_*.npz"),
                   key=lambda p: int(re.search(r"step_(\d+)", p.name).group(1)))
    if not paths:
        raise SystemExit(f"no step_*.npz under {args.ckpt_dir}")
    with np.load(paths[0], allow_pickle=True) as d0:
        shape = d0["solid"].shape[:2]
        wood0 = float(d0["specie_wood_S"].max())
    nx, ny = shape
    x_mm = (np.arange(nx) + 0.5) * dx * 1e3
    y_mm = (np.arange(ny) + 0.5) * dx * 1e3

    def panels(path):
        with np.load(path, allow_pickle=True) as d:
            f = {k: d[k] for k in d.files}
        out = [(k, (f[key][:, :, 0] if f[key].ndim == 3 else f[key]),
                lab, cm) for k, key, lab, cm in ROWS if key in f]
        # Trange is an AFFINE map (unclamp), not a clamp: the row
        # shows T in K, not the normalised S.
        out.append(("T_gas", lo + (hi - lo) * f["TF_S"][:, :, 0],
                    "gas temperature  (K)", "inferno"))
        out.append(("X", np.clip(1.0 - f["specie_wood_S"][:, :, 0] / wood0, 0.0, 1.0),
                    "conversion X = 1 - wood/wood0", "viridis"))
        return out

    stacks = [panels(p) for p in paths]
    keys = [k for k, *_ in stacks[0]]
    ncol, nrow = len(paths), len(keys)
    times = [float(np.load(p)["t"].reshape(-1)[0]) for p in paths]
    vmin = [min(s[i][1].min() for s in stacks) for i in range(nrow)]
    vmax = [max(s[i][1].max() for s in stacks) for i in range(nrow)]

    fig_w = 3.1 * ncol
    cell_h = (fig_w / ncol) * (nx / ny)
    deco = 0.60
    fig_h = nrow * (cell_h + deco) + 0.8
    fig, axes = plt.subplots(nrow, ncol, figsize=(fig_w, fig_h), squeeze=False)
    fig.subplots_adjust(left=0.055, right=0.90, bottom=0.35 / fig_h,
                        top=1 - 0.75 / fig_h,
                        hspace=deco / (cell_h + deco), wspace=0.14)

    for c, (path, stack, t) in enumerate(zip(paths, stacks, times)):
        for r, key in enumerate(keys):
            ax = axes[r][c]
            data, label, cmap = stack[r][1], stack[r][2], stack[r][3]
            im = ax.pcolormesh(x_mm, y_mm, data.T, shading="nearest", cmap=cmap,
                               vmin=vmin[r], vmax=vmax[r], rasterized=True)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(0, nx * dx * 1e3)
            ax.set_ylim(0, ny * dx * 1e3)
            ax.tick_params(labelsize=6)
            if c == 0:
                ax.set_ylabel("y (mm)", fontsize=7)
            if r == 0:
                ax.set_title(f"t = {t:.0f} s", fontsize=8)
            if r == nrow - 1:
                ax.set_xlabel("x (mm)", fontsize=7)
            if c == ncol - 1:
                cb = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.04)
                cb.ax.tick_params(labelsize=6)
                cb.ax.set_title(label, fontsize=6.5, pad=4)

    fig.suptitle(
        f"LBM2D biomass gasification (elementary gas-solid kinetics)   |   "
        f"{args.ckpt_dir.name}\n"
        f"dr = dz = {dx * 1e3:g} mm, aspect = equal   |   "
        f"reaction: wood + 1.25 O2 => 0.5 ash + 1.75 CO   |   "
        f"ash/wood consumed = mole stoichiometry 0.5",
        fontsize=8.5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"wrote {args.out}  ({len(paths)} frames x {len(keys)} rows, "
          f"dr = dz = {dx * 1e3:g} mm)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
