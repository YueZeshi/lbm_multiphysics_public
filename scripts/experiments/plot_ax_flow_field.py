"""Plot the ax flow field (r-z plane) from a checkpoint, leg by leg.

Role:
    Visual instrument for the ax high-resistance porous legs.  Reads the last
    ``.npz`` checkpoint of one or more legs and draws, per leg:

      * |u| (lattice units) on a log colour scale -- the pore-scale flow is the
        thing that dies when the Darcy drag gets large;
      * u_z (lattice units) -- the axial transport (the volatiles leave through
        this);
      * rho (lattice) -- the only pressure carrier of a weakly-compressible
        LBM, so the carrier saturation is visible here and nowhere else.

    The axisymmetric grid is cell-centred: ``r = (i + 0.5)·dx``,
    ``z = (j + 0.5)·dx`` (row 0 is the axis, the last row is the wall).

Callers:
    ``python scripts/experiments/plot_ax_flow_field.py --ckpt <dir> [...]``
    from a shell; the figures land in ``tests/docs/experiments/figs/``.

Dependencies:
    numpy + matplotlib (both already in the dev environment).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

DEFAULT_PARTICLE_R = 0.0127
DEFAULT_PARTICLE_Z = 0.15


def _last_checkpoint(path: pathlib.Path) -> pathlib.Path:
    """Return the newest ``*.npz`` inside ``path`` (or ``path`` itself)."""
    if path.is_file():
        return path
    cks = sorted(path.glob("*.npz"))
    if not cks:
        raise SystemExit(f"no .npz checkpoint under {path}")
    return cks[-1]


def _read(path: pathlib.Path):
    """Load one checkpoint into plain numpy arrays."""
    with np.load(path) as z:
        rho = np.asarray(z["rho"], dtype=float)          # (nr, nz)
        v = np.asarray(z["v"], dtype=float)              # (nr, nz, 3)
        solid = np.asarray(z["solid"], dtype=float)      # (nr, nz)
        t = float(np.asarray(z["t"])) if "t" in z else float("nan")
    return rho, v, solid, t


def _geometry(cfg_path, nr, nz):
    """Return (dx, particle radius, particle centre z) from the config."""
    dx, pr, pz = 1.0e-3, DEFAULT_PARTICLE_R, DEFAULT_PARTICLE_Z
    if cfg_path is None:
        return dx, pr, pz
    import yaml

    cfg = yaml.safe_load(pathlib.Path(cfg_path).read_text(encoding="utf-8"))
    basic = cfg.get("basic", {}) or {}
    for key in ("dx", "DX"):
        if basic.get(key) is not None:
            dx = float(basic[key])
    part = ((cfg.get("initialCondition", {}) or {}).get("solid", {}) or {}).get("particle", {}) or {}
    if part.get("radius") is not None:
        pr = float(part["radius"])
    if part.get("z") is not None:
        pz = float(part["z"])
    return dx, pr, pz


def _stats(rho, v, solid, dx):
    """Return the numbers that matter for the porous-drag discussion."""
    ur, uz = v[..., 0], v[..., 1]
    umag = np.hypot(ur, uz)
    pore = solid > 0.5
    free = ~pore
    out = {
        "umag_max": float(umag.max()),
        "umag_max_pore": float(umag[pore].max()) if pore.any() else float("nan"),
        "umag_mean_pore": float(umag[pore].mean()) if pore.any() else float("nan"),
        "umag_mean_free": float(umag[free].mean()) if free.any() else float("nan"),
        "uz_max_pore": float(np.abs(uz[pore]).max()) if pore.any() else float("nan"),
        "rho_min": float(rho.min()),
        "rho_max": float(rho.max()),
        "rho_mean_pore": float(rho[pore].mean()) if pore.any() else float("nan"),
        "pore_cells": int(pore.sum()),
    }
    return out


def _panel(ax, data, extent, title, vmin=None, vmax=None, cmap="viridis", log=False):
    """Draw one field with the particle outline on top."""
    if log:
        m = np.maximum(data, 1e-12)
        im = ax.imshow(np.log10(m), origin="lower", extent=extent, aspect="auto",
                       cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    else:
        im = ax.imshow(data, origin="lower", extent=extent, aspect="auto",
                       cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("z [m]", fontsize=8)
    ax.set_ylabel("r [m]", fontsize=8)
    ax.tick_params(labelsize=7)
    return im


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", required=True,
                    help="checkpoint dir or .npz (repeatable, one column per leg)")
    ap.add_argument("--label", action="append", default=None,
                    help="column label (repeatable; defaults to the directory name)")
    ap.add_argument("--config", default=None, help="config for dx / particle geometry")
    ap.add_argument("--out", default="tests/docs/experiments/figs/ax_flow_field.png")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    labels = args.label or []
    if labels and len(labels) != len(args.ckpt):
        raise SystemExit("--label count must match --ckpt count")

    legs = []
    for k, raw in enumerate(args.ckpt):
        path = pathlib.Path(raw)
        ck = _last_checkpoint(path)
        rho, v, solid, t = _read(ck)
        dx, pr, pz = _geometry(args.config, rho.shape[0], rho.shape[1])
        nr, nz = rho.shape
        r = (np.arange(nr) + 0.5) * dx
        z = (np.arange(nz) + 0.5) * dx
        extent = (z[0], z[-1], r[0], r[-1])
        st = _stats(rho, v, solid, dx)
        label = labels[k] if labels else path.name
        legs.append(dict(label=label, ckpt=ck, rho=rho, v=v, solid=solid, t=t,
                         dx=dx, pr=pr, pz=pz, extent=extent, r=r, z=z, stats=st))

        print(f"[flow] {label}: {ck}")
        print(f"   t = {t:.3f} s   grid = {nr} x {nz}   dx = {dx:g} m")
        print(f"   |u| max (whole domain) = {st['umag_max']:.6g} LU")
        print(f"   |u| max inside particle = {st['umag_max_pore']:.6g} LU")
        print(f"   |u| mean inside particle = {st['umag_mean_pore']:.6g} LU"
              f"   (free gas {st['umag_mean_free']:.6g} LU)")
        print(f"   |u_z| max inside particle = {st['uz_max_pore']:.6g} LU")
        print(f"   rho range = [{st['rho_min']:.6g}, {st['rho_max']:.6g}]"
              f"   mean inside particle = {st['rho_mean_pore']:.6g}")
        print(f"   pore cells = {st['pore_cells']}")

    nleg = len(legs)
    fig, axes = plt.subplots(3, nleg, figsize=(4.4 * nleg, 10.0), squeeze=False)
    for c, leg in enumerate(legs):
        rho, v = leg["rho"], leg["v"]
        umag = np.hypot(v[..., 0], v[..., 1])
        uz = v[..., 1]
        vmax_umag = max(l["stats"]["umag_max"] for l in legs)
        vmin_umag = min(l["stats"]["umag_max_pore"] for l in legs if l["stats"]["umag_max_pore"] > 0)
        im = _panel(axes[0][c], umag, leg["extent"],
                    f"{leg['label']}  |u| [LU]", vmin=np.log10(max(vmin_umag, 1e-12)),
                    vmax=np.log10(vmax_umag), log=True, cmap="magma")
        fig.colorbar(im, ax=axes[0][c], fraction=0.046, pad=0.03,
                     label="log10 |u| [LU]").ax.tick_params(labelsize=7)
        _panel(axes[1][c], uz, leg["extent"], f"{leg['label']}  u_z [LU]",
               cmap="coolwarm")
        imr = _panel(axes[2][c], rho, leg["extent"], f"{leg['label']}  rho (lattice)",
                     cmap="viridis")
        fig.colorbar(imr, ax=axes[2][c], fraction=0.046, pad=0.03,
                     label="rho").ax.tick_params(labelsize=7)

        # particle outline on every panel
        for a in axes[:, c]:
            th = np.linspace(0, 2 * np.pi, 200)
            a.plot(leg["pz"] + leg["pr"] * np.cos(th), leg["pr"] * np.sin(th),
                   color="white", lw=1.0, ls="--")
    if args.title:
        fig.suptitle(args.title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985 if args.title else 1.0))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"[flow] wrote {out} and {out.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
