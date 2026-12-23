"""plot_ax_pyro_fields.py -- axisymmetric (LBM_ax) pyrolysis FIELD maps, dr == dz.

Two rules, both load-bearing:

1. **dr == dz, drawn as such.**  One ``spaceControl.DX`` drives both axes in the
   axisymmetric loader, so every cell is DX wide in BOTH directions -- the
   equality is structural, not a coincidence to be checked.  A panel drawn with
   ``aspect='auto'`` would silently rescale one axis and turn an axisymmetric
   result into a lie, so every panel is ``aspect='equal'`` and the axis limits
   come from the CELL COUNTS (``nr*dx``, ``nz*dx``), not from the nominal
   ``spaceControl.geometry``: the radial extent actually built is half a cell
   larger than the declared radius, because the axis is the left FACE of row 0
   and the centres sit at ``r_i = (i+0.5)*dx``.
   ``--z-window Z0,Z1`` crops the axial view for the case where the feature is
   mm-scale inside a long tube; it does not touch the cell aspect.
2. **One colour scale per row.**  A time series whose panels rescale themselves
   shows nothing; the row's vmin/vmax come from the first and last frame.

The velocity layout is CHECKED, not assumed.  See ``AX_VEL_COMPONENTS`` and
``check_velocity_layout``: reading ``v[..., 2]`` as the axial component yields an
identically-zero field that still renders as a clean, plausible blue panel.

Usage
-----
    python scripts/experiments/plot_ax_pyro_fields.py \
        --ckpt-dir ckpt_ax_iso \
        --config   configs/studies/thick_particle_ax_iso.yaml \
        --out-dir  _tmp/ax_iso_viz \
        --frames 5 --z-window 135,165 \
        --species "wood:specie_wood_S:magma,char:specie_char_S:magma"

Outputs
-------
<out-dir>/fields_grid.png    rows = fields, cols = times
<out-dir>/flow_field.png     flow detail of the last frame
<out-dir>/field_readout.txt  per-frame min/max / solid-mean table
<out-dir>/<name>.gif         with --gif: the same rows, animated over time.
                             With --compare-ckpt-dir the GIF is side-by-side
                             (one column group per arm) on ONE shared scale, so
                             a difference in the animation is a difference in
                             the physics and not a difference in the colour map.

GIF colour scales differ from the grid PNG on purpose: the grid is allowed to
scale on first+last frame because it is read panel by panel, while an animation
rescales itself out of existence -- a growing front looks identical if the scale
grows with it. So --gif takes vmin/vmax over EVERY frame of EVERY arm.

``--out-prefix`` is prepended to every filename so several windows or arms can
be rendered into one directory; without it the fixed names below overwrite each
other's PNGs.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

SOLID_SPECIES = ("wood", "moisture", "intermediate", "char")
GAS_SPECIES = ("tar", "syngas", "N2")

# ax velocity layout: the checkpoint's ``v`` is (nr, nz, 3) ordered
# (u_r, u_z, u_theta) -- NOT the Cartesian (u_x, u_y, u_z) a 2D reader assumes.
# Established empirically, not by convention: the inlet BC stamps
# ``velocity: [u_r, u_z] = [0, 0.04]`` and only component 1 picks that up
# (measured 0.03998 LU), component 0 stays ~1e-4 across the whole inlet face,
# and component 2 is identically zero (axisymmetric => no swirl).
# ``check_velocity_layout`` re-runs that test on the data instead of trusting it.
AX_VEL_COMPONENTS = (0, 1, 2)


def check_velocity_layout(v: np.ndarray, u_in_lu: float | None) -> str:
    """Confirm (u_r, u_z, u_theta) against the inlet BC; returns a verdict string.

    Guards the one silent failure mode of this script: reading the axial
    component as ``v[..., 2]`` yields an identically-zero field that still
    renders a clean, plausible-looking panel.
    """
    comps = [v[..., k] for k in AX_VEL_COMPONENTS]
    peak = max(float(np.abs(c).max()) for c in comps)
    if peak == 0.0:
        return "frame is still at rest (velocity field identically zero) -- SKIP"
    verdict = []
    if u_in_lu:
        # inlet block = the first two RADIAL rows x the first two AXIAL cells.
        block = np.abs(v[0:2, 0:2, :]).mean(axis=(0, 1))   # per component
        best = int(np.argmax(block))
        got = float(block[best])
        ok = abs(got - u_in_lu) < 0.02 * abs(u_in_lu) + 1e-9
        verdict.append(f"inlet {u_in_lu:.4g} LU matches component "
                       f"{AX_VEL_COMPONENTS[best]} (read {got:.4g}) -> "
                       f"{'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit(
                f"velocity layout check failed: no component reproduces the "
                f"configured inlet {u_in_lu:.4g} LU. "
                f"inlet-block means: {[round(float(x), 6) for x in block]}")
    sw = float(np.abs(comps[2]).max())
    verdict.append(f"component 2 (azimuthal) max |.| = {sw:.3g} "
                   f"({'zero: consistent with axisymmetric' if sw == 0.0 else 'NONZERO'})")
    return "; ".join(verdict)


def velocity_components(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(u_r, u_z) in lattice units, ax layout."""
    return v[:, :, AX_VEL_COMPONENTS[0]], v[:, :, AX_VEL_COMPONENTS[1]]


def inlet_lu(cfg) -> float | None:
    """Configured inlet axial speed converted to lattice units, or None."""
    try:
        vel = cfg["boundaryCondition"]["down"]["flow"]["velocity"]
        u_phys = float(vel[1])
    except (KeyError, IndexError, TypeError):
        return None
    dx = float(cfg["spaceControl"]["DX"])
    dt = float(cfg["timeControl"]["DT"])
    return u_phys * dt / dx


# -- io ---------------------------------------------------------------------
def load_ckpt(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def frame_times(paths: list[Path]) -> list[float]:
    """Physical time of each checkpoint, read from the ``t`` key."""
    out = []
    for p in paths:
        with np.load(p, allow_pickle=True) as d:
            out.append(float(np.asarray(d["t"]).reshape(-1)[0]))
    return out


def pick_frames(paths: list[Path], n: int) -> list[Path]:
    """Evenly spaced subset, always keeping the first and the last frame."""
    if n >= len(paths):
        return list(paths)
    idx = np.unique(np.linspace(0, len(paths) - 1, n).round().astype(int))
    return [paths[i] for i in idx]


def tranges(cfg) -> tuple[tuple[float, float], tuple[float, float]]:
    return (tuple(cfg["thermalPropertiesFluid"]["normalize"]["Trange"]),
            tuple(cfg["thermalPropertiesSolid"]["normalize"]["Trange"]))


def phys_T(S: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Normalised scalar state -> temperature (Trange is an AFFINE map, not a clamp)."""
    lo, hi = band
    return lo + (hi - lo) * S


def parse_species(spec: str | None):
    """``--species 'wood:specie_wood_S:magma,O2:specie_O2_S:viridis'``."""
    if not spec:
        return None
    out = []
    for item in spec.split(","):
        parts = [p.strip() for p in item.split(":") if p.strip()]
        if len(parts) < 2:
            raise SystemExit(f"--species entry {item!r} needs at least label:field")
        label, field = parts[0], parts[1]
        cmap = parts[2] if len(parts) > 2 else "magma"
        out.append((label, field, f"{label}  (kg/m3)", cmap))
    return out


def build_panels(f: dict, tr_f, tr_s, species_rows=None):
    """(panel key, data, label, cmap) in row order.

    Velocity is lattice units; species ``S`` fields are kg/m3 in this
    configuration (``diffusionForm: concentration`` + mass-based kinetics).
    ``species_rows`` overrides the auto-picked species rows -- needed when the
    case is not the Park pyrolysis family (the gasification leg has no
    tar/syngas).
    """
    v = f["v"]
    ur, uz = velocity_components(v)
    speed = np.hypot(ur, uz)
    rows = [
        ("|u|", speed, "gas speed |u|  (LU)", "viridis"),
        ("u_z", uz, "axial velocity u_z  (LU)", "RdBu_r"),
        ("u_r", ur, "radial velocity u_r  (LU)", "RdBu_r"),
        ("T_gas", phys_T(f["TF_S"], tr_f), "gas temperature  (K)", "inferno"),
        ("T_solid", phys_T(f["TS_S"], tr_s), "solid temperature  (K)", "inferno"),
        ("solid", f["solid"], "solid volume fraction", "Greys"),
    ]
    if species_rows:
        for key, field, label, cmap in species_rows:
            if field in f:
                rows.append((key, f[field], label, cmap))
        return rows
    for name in SOLID_SPECIES:
        key = f"specie_{name}_S"
        if key in f:
            rows.append((name, f[key], f"solid {name}  (kg/m3)", "magma"))
            break
    for name in GAS_SPECIES:
        if f"specie_{name}_S" in f:
            rows.append((name, f[f"specie_{name}_S"],
                         f"gas {name}  (kg/m3)", "magma"))
            break
    return rows


# -- figures ---------------------------------------------------------------
def draw_fields_grid(frames, cfg, out: Path, dpi: int, species_rows=None,
                     z_window=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr_f, tr_s = tranges(cfg)
    dx = float(cfg["spaceControl"]["DX"])
    times = frame_times(frames)
    stacks = [build_panels(load_ckpt(p), tr_f, tr_s, species_rows) for p in frames]
    keys = [k for k, *_ in stacks[0]]
    ncol, nrow = len(frames), len(keys)

    nr, nz = stacks[0][0][1].shape
    r_mm = (np.arange(nr) + 0.5) * dx * 1e3
    z_mm = (np.arange(nz) + 0.5) * dx * 1e3
    if z_window:
        z0, z1 = z_window
    else:
        z0, z1 = 0.0, nz * dx * 1e3
    ratio = (z1 - z0) / (nr * dx * 1e3)      # panel width / height, both in mm

    vmin = [min(s[i][1].min() for s in stacks) for i in range(nrow)]
    vmax = [max(s[i][1].max() for s in stacks) for i in range(nrow)]

    fig_w = 2.15 * ncol
    cell_h = (fig_w / ncol) / ratio
    deco = 0.62
    fig_h = nrow * (cell_h + deco) + 0.8
    fig, axes = plt.subplots(nrow, ncol, figsize=(fig_w, fig_h), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.90, bottom=0.35 / fig_h,
                        top=1 - 1.35 / fig_h,
                        hspace=deco / (cell_h + deco), wspace=0.10)

    for c, (path, stack, t) in enumerate(zip(frames, stacks, times)):
        for r, key in enumerate(keys):
            ax = axes[r][c]
            data, label, cmap = stack[r][1], stack[r][2], stack[r][3]
            im = ax.pcolormesh(z_mm, r_mm, data, shading="nearest", cmap=cmap,
                               vmin=vmin[r], vmax=vmax[r], rasterized=True)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(z0, z1)
            ax.set_ylim(0, nr * dx * 1e3)
            ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            ax.yaxis.set_major_locator(plt.MaxNLocator(3))
            ax.tick_params(labelsize=6)
            if c == 0:
                ax.set_ylabel("r (mm)", fontsize=7)
            if r == 0:
                ax.set_title(f"t = {t:.0f} s", fontsize=8)
            if r == nrow - 1:
                ax.set_xlabel("z (mm)", fontsize=7)
            if c == ncol - 1:
                cb = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.04)
                cb.ax.tick_params(labelsize=6)
                cb.ax.yaxis.set_major_formatter(
                    plt.FuncFormatter(lambda v, _: f"{v:.3g}"))
                # horizontal label ABOVE the bar: a rotated label of these
                # lengths collides with the tick numbers at this figure width
                cb.ax.set_title(label, fontsize=6.5, pad=4)

    geo = cfg["spaceControl"]["geometry"]
    fig.suptitle(
        f"ax (LBM_ax) pyrolysis fields   |   {Path(frames[0]).parent.name}\n"
        f"dr = dz = {dx * 1e3:g} mm (one spaceControl.DX drives both directions)   "
        f"nr = {nr}, nz = {nz}   |   aspect = equal\n"
        f"nominal geometry {geo[0] * 1e3:g} x {geo[1] * 1e3:g} mm; "
        f"built extent {nr * dx * 1e3:.3f} x {nz * dx * 1e3:.3f} mm "
        f"(radial half cell extra: the axis is a cell FACE)"
        + (f"\naxial view cropped to z in [{z0:g}, {z1:g}] mm" if z_window else ""),
        fontsize=8.5)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def draw_flow_field(frames, cfg, out: Path, dpi: int) -> None:
    """Flow detail of the last frame: speed map + streamlines + both components."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr_f, tr_s = tranges(cfg)
    dx = float(cfg["spaceControl"]["DX"])
    last = frames[-1]
    f = load_ckpt(last)
    t = frame_times(frames)[-1]
    v = f["v"]
    ur, uz = velocity_components(v)
    speed = np.hypot(ur, uz)
    nr, nz = speed.shape
    r_mm = (np.arange(nr) + 0.5) * dx * 1e3
    z_mm = (np.arange(nz) + 0.5) * dx * 1e3
    layout = check_velocity_layout(v, inlet_lu(cfg))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 2.9))
    spec = [
        (speed, "gas speed |u| (LU)", "viridis"),
        (uz, "u_z (LU)", "RdBu_r"),
        (ur, "u_r (LU)", "RdBu_r"),
    ]
    for ax, (data, label, cmap) in zip(axes, spec):
        lim = float(np.abs(data).max()) or 1e-12
        im = ax.pcolormesh(z_mm, r_mm, data, shading="nearest", cmap=cmap,
                           vmin=0.0 if data.min() >= 0 else -lim,
                           vmax=lim, rasterized=True)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(0, nz * dx * 1e3)
        ax.set_ylim(0, nr * dx * 1e3)
        ax.set_xlabel("z (mm)")
        ax.set_ylabel("r (mm)")
        ax.set_title(label, fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v:.3g}"))

    # streamlines on the speed panel, with the porous body outlined on top
    ax = axes[0]
    solid = f["solid"] > 0.5
    lw = 0.6 + 2.2 * (speed / (speed.max() or 1.0))
    ax.streamplot(z_mm, r_mm, uz, ur, color="w", linewidth=lw, density=1.1,
                  arrowsize=0.8, broken_streamlines=True)
    ax.contour(z_mm, r_mm, solid.astype(float), levels=[0.5],
               colors="0.15", linewidths=1.1)
    ax.set_title("gas speed |u| (LU)\nblack line = solid boundary",
                 fontsize=9)

    fig.suptitle(f"ax pyrolysis flow field at t = {t:.0f} s "
                 f"({last.name})   |   dr = dz = {dx * 1e3:g} mm, aspect = equal\n"
                 f"velocity layout (u_r, u_z, u_theta) = components "
                 f"{AX_VEL_COMPONENTS}: {layout}",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def arm_states(paths: list[Path], cfg, species_rows=None) -> dict:
    """One arm's stacked panels, ready for either the GIF or a comparison.

    Loads every frame ONCE (a GIF re-renders the same fields nrow times, and
    loading from the npz per frame would dominate the runtime).
    """
    tr_f, tr_s = tranges(cfg)
    stacks = [build_panels(load_ckpt(p), tr_f, tr_s, species_rows) for p in paths]
    return {"keys": [k for k, *_ in stacks[0]],
            "labels": [row[2] for row in stacks[0]],
            "cmaps": [row[3] for row in stacks[0]],
            "data": [[row[1] for row in s] for s in stacks],
            "times": frame_times(paths),
            "dx": float(cfg["spaceControl"]["DX"]),
            "shape": stacks[0][0][1].shape}


def compare_arms(a: dict, b: dict, la: str, lb: str) -> None:
    """Fail loudly if the two arms are not the same question asked twice.

    A side-by-side GIF of two DIFFERENT grids (or two different field lists) is
    worse than no GIF: it looks like a controlled comparison and is not one.
    """
    problems = []
    if a["shape"] != b["shape"]:
        problems.append(f"grid shape {a['shape']} vs {b['shape']}")
    if a["dx"] != b["dx"]:
        problems.append(f"DX {a['dx']:.3e} vs {b['dx']:.3e}")
    if a["keys"] != b["keys"]:
        problems.append(f"field rows {a['keys']} vs {b['keys']}")
    if len(a["data"]) != len(b["data"]):
        problems.append(f"frame count {len(a['data'])} vs {len(b['data'])}")
    if problems:
        raise SystemExit(
            f"arms {la!r} and {lb!r} are not comparable for a side-by-side GIF:\n  "
            + "\n  ".join(problems))


GIF_DEFAULT_ROWS = ("|u|", "T_gas", "T_solid")


def select_rows(keys: list[str], want: str | None) -> list[int]:
    """Indices of --gif-rows; unknown names raise with the list to pick from.

    With no --gif-rows the default is the three rows that actually move in a
    pyrolysis animation -- a full 8-row stack of 18:1 strips is unreadable, and
    the caller prints what was chosen so the narrowing is never silent.
    """
    if not want:
        picked = [k for k in GIF_DEFAULT_ROWS if k in keys]
        return [keys.index(k) for k in picked] if picked else list(range(len(keys)))
    idx = []
    for name in (w.strip() for w in want.split(",") if w.strip()):
        if name not in keys:
            raise SystemExit(f"--gif-rows entry {name!r} is not a panel; "
                             f"available: {keys}")
        idx.append(keys.index(name))
    return sorted(set(idx))


def draw_gif(arms: list[tuple[str, dict]], out: Path, dpi: int,
             duration_ms: int, rows: list[int], z_window=None,
             width_px: int = 900) -> int:
    """Animated field stack; one column per arm, one row per field, fixed scales.

    Returns the number of frames written (the caller asserts on it -- a GIF that
    silently contains one frame is the same 'ran but proved nothing' failure the
    repo already documents for its gates).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    nrow, ncol = len(rows), len(arms)
    nr, nz = arms[0][1]["shape"]
    dx = arms[0][1]["dx"] * 1e3                     # mm
    nframes = len(arms[0][1]["data"])
    r_mm = (np.arange(nr) + 0.5) * dx
    z_mm = (np.arange(nz) + 0.5) * dx
    z0, z1 = z_window if z_window else (0.0, nz * dx)
    ratio = (z1 - z0) / (nr * dx)                   # panel width / height

    # scales over EVERY frame of EVERY arm -- see the module docstring.
    vmin, vmax = [], []
    for r in rows:
        vals = [d[r] for _, a in arms for d in a["data"]]
        vmin.append(float(np.min([v.min() for v in vals])))
        vmax.append(float(np.max([v.max() for v in vals])))

    # Sized from the OUTPUT WIDTH, not from a fixed panel width: the aspect is
    # locked (dr = dz), so one of the two dimensions must give, and the one a
    # reader cares about is how many pixels across the animation is.  A 300 mm
    # x 16.5 mm tube at 1:1 is an 18:1 strip, so 900 px across buys 50 px of
    # radial detail -- which is why --z-window exists, and why the default row
    # set is small (8 such rows would be a 2000 px tall image).
    fig_w = width_px / dpi
    # The colourbar and the tick labels take ~9 % of the allocated width, so an
    # 'equal'-aspect box ends up shorter than its allocation and the leftover
    # shows up as invisible whitespace between rows.  Measured on this exact
    # layout: allocated 3.74 in vs drawn 3.40 in for a 30 mm z-window.
    usable = 0.91
    cell_h = usable * fig_w / ncol / ratio
    gap = 0.55                                   # inches, holds the row label
    fig_h = nrow * cell_h + max(0, nrow - 1) * gap + 1.75
    hspace = gap / cell_h

    images = []
    for i in range(nframes):
        fig, axes = plt.subplots(nrow, ncol, figsize=(fig_w, fig_h),
                                 squeeze=False)
        # Without this the figure keeps the rcParams dpi and width_px is a lie:
        # the pixel size comes out of fig_w * fig.dpi, not fig_w * dpi.
        fig.set_dpi(dpi)
        fig.subplots_adjust(left=0.055, right=0.93, bottom=0.30 / fig_h,
                            top=1 - 1.62 / fig_h,
                            hspace=hspace, wspace=0.12)
        for c, (label, a) in enumerate(arms):
            for r, ri in enumerate(rows):
                ax = axes[r][c]
                data = a["data"][i][ri]
                im = ax.pcolormesh(z_mm, r_mm, data, shading="nearest",
                                   cmap=a["cmaps"][ri], vmin=vmin[r],
                                   vmax=vmax[r], rasterized=True)
                ax.set_aspect("equal", adjustable="box")
                ax.set_xlim(z0, z1)
                ax.set_ylim(0, nr * dx)
                ax.xaxis.set_major_locator(plt.MaxNLocator(4))
                ax.yaxis.set_major_locator(plt.MaxNLocator(3))
                ax.tick_params(labelsize=6)
                if r < nrow - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel("z (mm)", fontsize=7)
                if c == 0:
                    ax.set_ylabel(f"{a['keys'][ri]}\nr (mm)", fontsize=7)
                if c == 0:
                    # The field name goes ABOVE the panel, not on the colourbar:
                    # a GIF frame is drawn with canvas.draw(), which ignores
                    # bbox_inches='tight', so anything hanging off the axes
                    # (a rotated colourbar title) is simply cut off.
                    ax.text(0.0, 1.03, a["labels"][ri], transform=ax.transAxes,
                            ha="left", va="bottom", fontsize=7)
                if c == ncol - 1:
                    cb = fig.colorbar(im, ax=ax, fraction=0.020, pad=0.03)
                    cb.ax.tick_params(labelsize=6)
                    cb.ax.yaxis.set_major_formatter(
                        plt.FuncFormatter(lambda v, _: f"{v:.3g}"))
        # fig.text rather than suptitle/ax.set_title: the vertical budget below
        # is computed in inches, so the three text rows cannot collide with each
        # other or with the row labels once the figure is rasterised.
        fig.text(0.5, 1 - 0.35 / fig_h,
                 f"LBM_ax fields   frame {i + 1}/{nframes}   t = "
                 f"{arms[0][1]['times'][i]:.1f} s",
                 ha="center", va="top", fontsize=9)
        fig.text(0.5, 1 - 0.78 / fig_h,
                 f"dr = dz = {dx:g} mm, shared scale over all {nframes} frames"
                 f"   |   z {z0:g}-{z1:g} of {nz * dx:g} mm"
                 + ("" if z_window else "  [UNCROPPED]"),
                 ha="center", va="top", fontsize=7.5)
        for c, (label, _a) in enumerate(arms):
            xc = 0.055 + (c + 0.5) * (0.93 - 0.055) / ncol
            fig.text(xc, 1 - 1.22 / fig_h, label, ha="center", va="top",
                     fontsize=8.5)
        fig.canvas.draw()
        images.append(Image.fromarray(
            np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)

    # A per-frame adaptive palette flickers (the palette itself changes under
    # the eyes), which reads as animation artefacting rather than physics.
    base = images[0].convert("P", palette=Image.ADAPTIVE, colors=255)
    pal = [base] + [im.quantize(palette=base, dither=Image.Dither.FLOYDSTEINBERG)
                    for im in images[1:]]
    pal[0].save(out, save_all=True, append_images=pal[1:],
                duration=duration_ms, loop=0, optimize=True)
    return len(images)


def write_readout(frames, cfg, out: Path, species_rows=None) -> None:
    tr_f, tr_s = tranges(cfg)
    times = frame_times(frames)
    lines = [
        "ax pyrolysis field readout  (frame, t[s], field, min, max, mean_in_solid)",
        f"solid band = TS Trange {tr_s}, gas band = TF Trange {tr_f}",
        "",
        f"{'frame':>16s} {'t[s]':>7s}  {'field':<12s} {'min':>12s} {'max':>12s} "
        f"{'mean(solid)':>12s}",
    ]
    nfields = 0
    for path, t in zip(frames, times):
        f = load_ckpt(path)
        solid = f["solid"] > 0
        for key, data, _label, _cmap in build_panels(f, tr_f, tr_s, species_rows):
            nfields += 1
            mean_s = float(data[solid].mean()) if solid.any() else float("nan")
            lines.append(f"{path.stem:>16s} {t:7.1f}  {key:<12s} "
                         f"{data.min():12.5g} {data.max():12.5g} {mean_s:12.5g}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"readout: {out}  ({len(frames)} frames x {nfields // len(frames)} fields)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt-dir", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--out-prefix", default="",
                    help="prepended to every output filename, so several "
                         "windows/arms can share one directory instead of "
                         "overwriting each other's fields_grid.png")
    ap.add_argument("--frames", type=int, default=6,
                    help="number of evenly spaced checkpoints to show (>=2)")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--species", default=None,
                    help="comma list of label:field[:cmap]; overrides the "
                         "auto-picked species rows (the Park family has "
                         "tar/syngas, the gasification leg does not)")
    ap.add_argument("--z-window", default=None,
                    help="Z0,Z1 in mm: crop the axial view. The cell aspect is "
                         "untouched so dr = dz still holds; use it when the "
                         "feature is mm-scale inside a long tube.")
    ap.add_argument("--gif", action="store_true",
                    help="also write an animated GIF of the field stack")
    ap.add_argument("--gif-name", default="ax_fields",
                    help="basename of the GIF (default: ax_fields)")
    ap.add_argument("--gif-frames", type=int, default=0,
                    help="time instants in the GIF (0 = every checkpoint)")
    ap.add_argument("--gif-rows", default=None,
                    help="comma list of panel keys to animate, e.g. "
                         '"T_solid,T_gas,|u|"; default = every row')
    ap.add_argument("--gif-duration", type=int, default=400,
                    help="milliseconds per GIF frame")
    ap.add_argument("--gif-width", type=int, default=900,
                    help="target GIF width in pixels (default 900). The aspect "
                         "is locked, so this sets the panel height too: a "
                         "30 mm z-window gives ~500 px per strip, the full "
                         "300 mm tube only ~50.")
    ap.add_argument("--gif-dpi", type=int, default=110,
                    help="rasterisation dpi of the GIF frames")
    ap.add_argument("--compare-ckpt-dir", default=None, type=Path,
                    help="second arm; with --gif the two arms are drawn "
                         "side-by-side on one shared colour scale")
    ap.add_argument("--compare-config", default=None, type=Path,
                    help="config of the second arm (default: --config)")
    args = ap.parse_args()

    import matplotlib  # noqa: F401  (fail fast before loading checkpoints)
    matplotlib.use("Agg")
    from ruamel.yaml import YAML

    paths = sorted(args.ckpt_dir.glob("step_*.npz"),
                   key=lambda p: int(re.search(r"step_(\d+)", p.name).group(1)))
    if len(paths) < 2:
        raise SystemExit(f"need >=2 checkpoints in {args.ckpt_dir}, found {len(paths)}")
    chosen = pick_frames(paths, max(2, args.frames))

    cfg = YAML(typ="safe").load(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    species_rows = parse_species(args.species)
    zw = None
    if args.z_window:
        zw = tuple(float(x) for x in args.z_window.split(","))

    grid = args.out_dir / f"{args.out_prefix}fields_grid.png"
    draw_fields_grid(chosen, cfg, grid, args.dpi, species_rows, zw)
    print(f"wrote {grid}")

    flow = args.out_dir / f"{args.out_prefix}flow_field.png"
    draw_flow_field(chosen, cfg, flow, args.dpi)
    print(f"wrote {flow}")

    write_readout(chosen, cfg,
                  args.out_dir / f"{args.out_prefix}field_readout.txt",
                  species_rows)

    if args.gif:
        gf = (paths if args.gif_frames <= 0
              else pick_frames(paths, max(2, args.gif_frames)))
        arm_a = arm_states(gf, cfg, species_rows)
        arms = [(args.ckpt_dir.name, arm_a)]
        if args.compare_ckpt_dir:
            cfg_b = cfg
            if args.compare_config:
                cfg_b = YAML(typ="safe").load(
                    args.compare_config.read_text(encoding="utf-8"))
            paths_b = sorted(args.compare_ckpt_dir.glob("step_*.npz"),
                             key=lambda p: int(re.search(r"step_(\d+)",
                                                         p.name).group(1)))
            if len(paths_b) < 2:
                raise SystemExit(f"need >=2 checkpoints in "
                                 f"{args.compare_ckpt_dir}, found {len(paths_b)}")
            gb = (paths_b if args.gif_frames <= 0
                  else pick_frames(paths_b, max(2, args.gif_frames)))
            arm_b = arm_states(gb, cfg_b, species_rows)
            compare_arms(arm_a, arm_b, arms[0][0],
                         args.compare_ckpt_dir.name)
            arms.append((args.compare_ckpt_dir.name, arm_b))

        rows = select_rows(arm_a["keys"], args.gif_rows)
        gif = args.out_dir / f"{args.out_prefix}{args.gif_name}.gif"
        n = draw_gif(arms, gif, args.gif_dpi, args.gif_duration, rows, zw,
                     args.gif_width)
        # A GIF that silently holds one frame, or zero bytes, is the repo's
        # 'ran but proved nothing' failure -- refuse to call it written.
        if n < 2:
            raise SystemExit(f"GIF has {n} frame(s); need >=2 to animate")
        if gif.stat().st_size < 1024:
            raise SystemExit(f"{gif} is {gif.stat().st_size} bytes -- too small "
                             f"to contain {n} frames")
        print(f"wrote {gif}  ({n} frames, {len(arms)} arm(s), "
              f"rows {[arm_a['keys'][r] for r in rows]}, "
              f"{gif.stat().st_size / 1e6:.2f} MB)")

    dx = float(cfg["spaceControl"]["DX"])
    f0 = load_ckpt(chosen[0])
    nr, nz = f0["rho"].shape
    layout = check_velocity_layout(load_ckpt(chosen[-1])["v"], inlet_lu(cfg))
    print(f"velocity layout  : {layout}")
    print(f"grid: nr={nr} nz={nz} dx={dx:.3e} m -> dr = dz = {dx * 1e3:g} mm "
          f"(one DX drives both directions); built extent "
          f"{nr * dx * 1e3:.4f} x {nz * dx * 1e3:.4f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
