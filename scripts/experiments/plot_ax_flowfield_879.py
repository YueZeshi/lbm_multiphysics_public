"""Render the axisymmetric flow field of a finished leg from its checkpoint.

Role:
    The VTK writer is driven by ``vtk.interval`` in PHYSICAL seconds, so most exploration
    legs only ever wrote step 0 (R53).  The checkpoints carry the full fields, so this
    script rebuilds the r-z maps from ``runs/ckpt_*/step_*.npz``: velocity magnitude with
    a coarsened quiver, gas temperature, solid temperature and the remaining wood
    fraction, zoomed on the particle.  It also prints the flow check numbers (max |v|,
    velocity inside the particle, inflow value) so a picture is never the only evidence.
Callers:
    manual inspection of a leg; ``--write`` drops a png+pdf under tests/docs/experiments/figs/.
    Run: python scripts/experiments/plot_ax_flowfield_879.py --ckpt runs/ckpt_axT879_radband
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FIGS = REPO / "tests/docs/experiments/figs"


def load_frame(ckpt: Path, step: int | None) -> dict[str, np.ndarray]:
    files = sorted(ckpt.glob("step_*.npz"))
    if not files:
        raise SystemExit(f"no checkpoints under {ckpt}")
    if step is None:
        path = files[-1]
    else:
        want = f"step_{step:07d}.npz"
        path = ckpt / want
        if not path.exists():
            raise SystemExit(f"{want} not found under {ckpt}")
    with np.load(path) as z:
        return {k: z[k] for k in z.files if k in (
            "v", "rho", "solid", "TF_S", "TS_S", "specie_wood_S", "TS_radiation_surface",
            "coefDarcy", "t",
        )} | {"_path": str(path)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="runs/ckpt_axT879_radband")
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=5e-3)
    ap.add_argument("--trange", default="250,2300", help="temperature normalisation band [K,K]")
    ap.add_argument("--r-max", type=float, default=30.0, help="zoom radius [mm]")
    ap.add_argument("--z-lo", type=float, default=105.0)
    ap.add_argument("--z-hi", type=float, default=195.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    ckpt = REPO / args.ckpt if not Path(args.ckpt).is_absolute() else Path(args.ckpt)
    frame = load_frame(ckpt, args.step)
    v = frame["v"]
    nr, nz = v.shape[:2]
    r = np.arange(nr) * args.dx * 1e3          # mm
    zz = np.arange(nz) * args.dx * 1e3
    t_lo, t_hi = (float(s) for s in args.trange.split(","))
    to_k = lambda a: t_lo + a * (t_hi - t_lo)  # noqa: E731

    vr = v[..., 0] * args.dx / args.dt * 1e3   # mm/s (LU -> physical)
    vz = v[..., 1] * args.dx / args.dt * 1e3
    speed = np.hypot(vr, vz)
    solid = frame["solid"] > 0.0
    wood = frame["specie_wood_S"] / 630.0

    inside = speed[solid]
    print(f"frame      {Path(frame['_path']).name}  t = {float(frame['t']):.1f} s")
    print(f"grid       nr={nr} nz={nz}  dx={args.dx*1e3:g} mm  solid cells={int(solid.sum())}")
    print(f"|u|        max = {speed.max():.3f} mm/s at (r={r[np.unravel_index(speed.argmax(), speed.shape)[0]]:.1f}, "
          f"z={zz[np.unravel_index(speed.argmax(), speed.shape)[1]]:.1f}) mm")
    print(f"|u| inside particle: max = {inside.max():.4f} mm/s, mean = {inside.mean():.4f} mm/s")
    free = ~solid
    print(f"vz         mean outside the particle = {vz[free].mean():.3f} mm/s  "
          f"(inlet column z<5 mm: {vz[:, zz < 5.0].mean():.3f} mm/s)")
    print(f"|u|        mean outside = {speed[free].mean():.3f} mm/s, "
          f"mean inside = {speed[solid].mean():.3f} mm/s "
          f"=> inside/outside = {speed[solid].mean() / speed[free].mean():.3f}")
    print(f"rho        {frame['rho'].min():.4f} .. {frame['rho'].max():.4f} "
          f"(max inside particle = {frame['rho'][solid].max():.4f})")
    print(f"Tf         {to_k(frame['TF_S']).min():.1f} .. {to_k(frame['TF_S']).max():.1f} K")
    print(f"Ts         {to_k(frame['TS_S']).min():.1f} .. {to_k(frame['TS_S']).max():.1f} K")
    print(f"wood left  {wood[solid].mean():.3f} (solid-cell mean), rho {frame['rho'].min():.4f}..{frame['rho'].max():.4f}")

    rmask = r <= args.r_max
    zmask = (zz >= args.z_lo) & (zz <= args.z_hi)
    extent = (r[rmask][0], r[rmask][-1], zz[zmask][0], zz[zmask][-1])

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 9.6), dpi=170, layout="constrained")
    (ax_u, ax_tf), (ax_ts, ax_wood) = axes

    mesh = ax_u.pcolormesh(r[rmask], zz[zmask], speed[np.ix_(rmask, zmask)].T,
                           cmap="viridis", shading="auto")
    step = 4
    ax_u.quiver(r[rmask][::step], zz[zmask][::step],
                vr[np.ix_(rmask, zmask)][::step, ::step].T,
                vz[np.ix_(rmask, zmask)][::step, ::step].T,
                color="#101010", scale=260, width=0.0020,
                headwidth=3.0, headlength=3.4, alpha=0.55)
    ax_u.text(0.97, 0.96, f"$|u|_{{in}}/|u|_{{out}}$ = {inside.mean() / speed[~solid].mean():.2f}",
              transform=ax_u.transAxes, color="#101010", fontsize=8.6, va="top", ha="left")
    fig.colorbar(mesh, ax=ax_u, label="|u|  (mm/s)")
    ax_u.set_title("(a) velocity magnitude + direction", fontsize=10)

    mesh = ax_tf.pcolormesh(r[rmask], zz[zmask], to_k(frame["TF_S"])[np.ix_(rmask, zmask)].T,
                            cmap="inferno", shading="auto")
    fig.colorbar(mesh, ax=ax_tf, label="gas temperature  $T_f$  (K)")
    ax_tf.set_title("(b) gas temperature", fontsize=10)

    mesh = ax_ts.pcolormesh(r[rmask], zz[zmask], to_k(frame["TS_S"])[np.ix_(rmask, zmask)].T,
                            cmap="magma", shading="auto")
    fig.colorbar(mesh, ax=ax_ts, label="solid temperature  $T_s$  (K)")
    ax_ts.set_title("(c) solid temperature (bulk = 0 in the free stream)", fontsize=10)

    mesh = ax_wood.pcolormesh(r[rmask], zz[zmask], wood[np.ix_(rmask, zmask)].T,
                              cmap="YlGn_r", shading="auto", vmin=0.0, vmax=1.0)
    fig.colorbar(mesh, ax=ax_wood, label="remaining wood fraction (-)")
    ax_wood.set_title("(d) unburnt wood fraction", fontsize=10)

    for ax in (ax_u, ax_tf, ax_ts, ax_wood):
        ax.set_xlim(0.0, args.r_max)
        ax.set_ylim(args.z_lo, args.z_hi)
        ax.set_xlabel("r (mm)")
        ax.set_ylabel("z (mm)")
        ax.set_aspect("equal")
        ax.add_patch(Circle((0.0, 150.0), 12.7, fill=False, lw=1.1, ec="white", ls="--"))

    fig.suptitle(
        f"ax 879 K park_macro - {args.tag or ckpt.name}  (t = {float(frame['t']):.0f} s)\n"
        f"|u|max = {speed.max():.2f} mm/s, inside particle mean |u| = {inside.mean():.4f} mm/s",
        fontsize=10,
    )
    if args.write:
        FIGS.mkdir(parents=True, exist_ok=True)
        out = FIGS / f"ax_T879_flowfield_{args.tag or ckpt.name}_t{float(frame['t']):.0f}s.png"
        fig.savefig(out)
        fig.savefig(out.with_suffix(".pdf"))
        print(f"figure {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
