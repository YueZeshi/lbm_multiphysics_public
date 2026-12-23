"""plot_ax_flowfield_strip.py — LBM_ax 流场长条形可视化（dr == dz 等比例）。

**为什么单独一个脚本**：默认的 `imshow`/`pcolormesh` 用 `aspect='auto'`，
会把 20 mm x 300 mm 的炉管拉成正方形——轴对称算例的径向/轴向结构全部失真。
本脚本强制 `aspect='equal'` 并把 r 当 y、z 当 x，于是域按真实比例渲染成
**长条**（本例 1:15）。

**数据源是 checkpoint 的 npz**（不是 .vts）：自包含、无 VTK 解析、且与
续算用的是同一份状态——画出来的就是那条腿真正算出来的场。

用法：
    python scripts/experiments/plot_ax_flowfield_strip.py \
        --ckpt checkpoint_ax688_run_surf_ofgas_20s/step_0600000.npz \
        --config configs/ax688_diag_surf_ofgas.yaml \
        --out _tmp/ax_audit/flowfield_strip.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML

PANELS = ("|u|", "T_gas", "T_solid", "wood")


def load(ckpt: Path):
    d = np.load(ckpt, allow_pickle=True)
    return {k: d[k] for k in d.files}


def trange_of(cfg):
    return (cfg["thermalPropertiesFluid"]["normalize"]["Trange"],
            cfg["thermalPropertiesSolid"]["normalize"]["Trange"])


def panel_data(fields, name, trange_f, trange_s):
    v = fields["v"]
    speed = np.sqrt((v ** 2).sum(axis=-1))
    # ax velocity layout is (u_r, u_z, u_theta) -- component 2 is the azimuthal
    # slot, which an axisymmetric solver leaves identically zero.  Verified on
    # this case at t = 192 s: the inlet BC (velocity: [0, 0.01] m/s = 0.04 LU)
    # is reproduced by component 1 at 0.04004 LU, component 0 stays ~1e-4 across
    # the whole inlet face, and component 2 is exactly 0.  Reading v[:, :, 2]
    # as the axial velocity therefore plots a field of zeros; scripts/experiments/
    # plot_ax_pyro_fields.py::check_velocity_layout re-runs this test.
    uz = v[:, :, 1]
    Tg = trange_f[0] + (trange_f[1] - trange_f[0]) * fields["TF_S"]
    Ts = trange_s[0] + (trange_s[1] - trange_s[0]) * fields["TS_S"]
    wood = fields.get("specie_wood_S")
    if name == "|u|":
        return speed, "velocity magnitude |u| (LU)", "viridis"
    if name == "uz":
        return uz, "axial velocity u_z (LU)", "coolwarm"
    if name == "T_gas":
        return Tg, "gas temperature (K)", "inferno"
    if name == "T_solid":
        return Ts, "solid temperature (K)", "inferno"
    if name == "solid":
        return fields["solid"], "solid volume fraction", "viridis"
    if name == "wood" and wood is not None:
        return wood, "wood density (kg/m3)", "viridis"
    raise SystemExit(f"unknown panel {name!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--panels", default="|u|,uz,T_gas,T_solid,wood",
                    help="comma list of: |u| | uz | T_gas | T_solid | solid | wood")
    ap.add_argument("--dpi", type=int, default=160)
    ap.add_argument("--vmin-vmax", default=None,
                    help="comma list of vmin:vmax, one per panel (fixed scales "
                         "are what make two time steps comparable)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = YAML(typ="safe").load(open(args.config, encoding="utf-8"))
    trange_f, trange_s = trange_of(cfg)
    dx = float(cfg["spaceControl"]["DX"])
    geo = cfg["spaceControl"]["geometry"]

    fields = load(args.ckpt)
    nr, nz = fields["rho"].shape
    # cell-centre axes; the domain is r in [0, R], z in [0, L]
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx

    names = [p.strip() for p in args.panels.split(",") if p.strip()]
    n = len(names)
    ratio = nz / nr                       # z-extent / r-extent (here 15:1)
    # One strip per panel, stacked.  Each strip must be drawn at its true aspect
    # (width / ratio inches tall); everything above that is decoration.  Laying
    # this out by hand instead of tight_layout: a 1:15 strip with axis labels
    # does not survive the tight_layout solver (it collapses the axes).
    fig_w = 8.0
    strip_h = fig_w / ratio
    deco = 0.95                           # title + tick labels + colorbar per panel
    fig_h = n * (strip_h + deco) + 0.35
    fig, axes = plt.subplots(n, 1, figsize=(fig_w, fig_h), squeeze=False)
    fig.subplots_adjust(left=0.10, right=0.88, top=1.0 - 0.30 / fig_h,
                        bottom=0.35 / fig_h, hspace=deco / (strip_h + deco))

    for idx, (ax, name) in enumerate(zip(axes[:, 0], names)):
        data, label, cmap = panel_data(fields, name, trange_f, trange_s)
        # pcolormesh, NOT imshow: imshow on the transposed (F-order) field drew a
        # spurious horizontal line across the whole domain instead of the
        # particle — caught by a three-way A/B against pcolormesh.  pcolormesh
        # also places each cell between its own centre coordinates, so the
        # cell-centred grid (r_i = (i+0.5)dx) is drawn with no half-cell shift.
        im = ax.pcolormesh(z, r, data, shading="nearest", cmap=cmap,
                           rasterized=True)
        ax.set_aspect("equal", adjustable="box")
        ax.set_ylim(0, nr * dx)
        ax.set_xlim(0, nz * dx)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 1e3:g}"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 1e3:g}"))
        ax.tick_params(labelsize=7)
        ax.set_ylabel("r (mm)", fontsize=8)
        ax.set_title(f"{label}    [dr = dz = {dx * 1e3:g} mm]", fontsize=9)
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
        cb.ax.tick_params(labelsize=7)
        cb.ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v:.3g}"))
    axes[-1, 0].set_xlabel("z (mm)", fontsize=8)
    fig.suptitle(f"ax flow field strip   |   {args.ckpt.name}   |   "
                 f"aspect = equal (dr = dz)", fontsize=10)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print(f"wrote {args.out}  ({fig_w:g}x{fig_h:.1f} in, aspect=equal, "
          f"domain {geo[0] * 1e3:g} x {geo[1] * 1e3:g} mm, "
          f"dr=dz={dx * 1e3:g} mm, strip {ratio:.0f}:1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
