"""Ax icon: thermally-thick particle pyrolysis, field animation (GIF) for diagnosis.

Role:
    Runs one ax pyrolysis leg step by step, samples the whole (r, z) field every
    ``--frame-every`` steps and assembles an animated GIF of the quantities worth
    diagnosing -- temperature, lattice density, REAL gas density, wood/tar/syngas
    mass fractions and the axial gas velocity -- so a human can see WHERE the gas
    is being born, whether it leaves the particle, and whether the source/flow
    book stays sane.

    It is a DIAGNOSTIC driver: it disables VTK / checkpoint / sampling (those
    writing runs/ would cost more than the run) and drives the private
    ``SimulationRunner`` phases exactly the way ``run()`` does.

    Why the host readback is safe here: one ``to_numpy()`` per field per frame
    (every ``--frame-every`` steps), not per step.  Any per-step readback would
    dominate the step cost (R34's spirit: instruments must not reshape the
    kernel sequence; a read between steps does not).

Callers:
    ``python scripts/experiments/ax_thick_particle_pyro_gif.py`` (see -h);
    evidence for the pyrolysis screens recorded in
    ``tests/docs/experiments/``.
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np

LOG = logging.getLogger("ax_pyro_gif")


def _build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--frame-every", type=int, default=300,
                   help="steps between animation frames (default 300)")
    p.add_argument("--hot-ic", type=float, default=0.0,
                   help="start TF/TS at this K instead of the config's initialCondition")
    p.add_argument("--wall-t", type=float, default=0.0,
                   help="override the `right` thermalFluid fixedValue [K] (0 = keep config)")
    p.add_argument("--inlet-t", type=float, default=0.0,
                   help="override the `down` thermalFluid fixedValue [K] (0 = keep config)")
    p.add_argument("--pressure-evolution", choices=("on", "off"), default="on")
    p.add_argument("--projection", choices=("off", "on"), default="off")
    p.add_argument("--momentum", dest="momentum", action="store_true", default=True)
    p.add_argument("--no-momentum", dest="momentum", action="store_false")
    p.add_argument("--out-dir", default="runs/ax_pyro_gif")
    p.add_argument("--gif", default=None)
    p.add_argument("--fps", type=float, default=6.0)
    p.add_argument("--px-per-cell", type=float, default=4.0)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--window", type=float, nargs=4, default=None,
                   metavar=("Z0", "Z1", "R0", "R1"),
                   help="crop the panels to this z/r box [m]; default = whole domain")
    return p


def _state(lb):
    """Snapshot the fields the animation shows (all as (nr, nz) float64)."""
    def dense(x):
        a = np.asarray(x, dtype=np.float64)
        while a.ndim > 2 and a.shape[-1] == 1:
            a = a[..., 0]
        return np.squeeze(a)

    tf = lb.TF
    T = tf.v_ref + dense(tf.S.to_numpy()) * tf.v_scale
    rho_lat = dense(lb.rho.to_numpy())
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    uz = v[..., 1] if v.ndim >= 3 else v
    u_ref = float(lb.dx) / float(lb.dt)          # lattice -> SI velocity
    out = {"T": T, "rho_lat": rho_lat, "u_z": np.squeeze(uz) * u_ref}
    if float(getattr(lb, "_gas_p0", 0.0)) > 0.0 and float(getattr(lb, "_gas_R", 0.0)) > 0.0:
        p0 = float(lb._gas_p0)
        r_mix = float(lb._gas_R)
        field = getattr(lb, "_p_rho_g", None)
        seeded = getattr(lb, "_p_seeded", None)
        if field is not None and seeded is not None and int(seeded[None]) > 0:
            out["rho_g"] = dense(field.to_numpy())
        else:
            out["rho_g"] = p0 / (r_mix * np.maximum(T, 1.0))
    species = {}
    for sp in getattr(lb, "species", None) or []:
        try:
            species[sp.name] = dense(sp.S.to_numpy())
        except Exception:  # noqa: BLE001 -- a missing field must not kill the animation
            continue
    out["species"] = species
    out["drho"] = dense(lb.drho.to_numpy()) if hasattr(lb, "drho") else None
    return out


def _fields(cfg):
    out = cfg.setdefault("outputControl", {})
    out.setdefault("vtk", {})["interval"] = 1.0e30
    out.setdefault("checkpoint", {})["enabled"] = False
    if "sampling" in cfg:
        cfg["sampling"]["interval"] = 1.0e30
    return cfg


def _configure(cfg, args):
    from LBM.config import load_config  # noqa: F401 -- documents the contract

    steps = int(args.steps)
    dt_cfg = float(cfg["timeControl"].get("DT", 1.0))
    cfg["timeControl"]["steps"] = steps
    cfg["timeControl"]["endTime"] = steps * dt_cfg
    basic = cfg.setdefault("basic", {})
    if args.projection == "off":
        basic["pyroVolumeProjection"] = False
        basic.pop("pyroVolumeProjectionDemand", None)
        basic.pop("pyroVolumeProjectionIters", None)
    else:
        basic["pyroVolumeProjection"] = True
        basic.setdefault("pyroVolumeProjectionDemand", "source")
        basic.setdefault("pyroVolumeProjectionIters", 300)
    if args.pressure_evolution == "on":
        basic["pressureEvolution"] = True
        basic["pressureSourceMomentum"] = bool(args.momentum)
    else:
        basic["pressureEvolution"] = False
        basic.pop("pressureSourceMomentum", None)
    flow = cfg.setdefault("flowProperties", {})
    gas = dict(flow.get("gasState") or {})
    gas.setdefault("referencePressure", 101325.0)
    flow["gasState"] = gas
    # The outlet here is a directed-open z face, so the transparent
    # missing-population closure applies to TF and every species.  It used to
    # need `openZScalarBC: true`; that key is retired (2026-11-15) because the
    # closure became the standard path -- without it the face acted as a
    # permanent cold sink (measured: TF at z=L ran 350 K vs 688 K on h300), which
    # would make this animation a picture of that sink instead of the pyrolysis.
    if args.hot_ic > 0.0:
        th = cfg.setdefault("initialCondition", {}).setdefault("thermal", {})
        for key in ("T", "TF", "TS"):
            th[key] = float(args.hot_ic)
        LOG.info("hot start: TF/TS = %.1f K", args.hot_ic)
    bc = cfg.get("boundaryCondition") or {}
    for face, value, flag in (("right", "wall_t", args.wall_t),
                              ("down", "inlet_t", args.inlet_t)):
        if flag > 0.0:
            face_bc = bc.setdefault(face, {}).setdefault("thermalFluid", {})
            face_bc["type"] = "fixedValue"
            face_bc["value"] = float(flag)
            LOG.info("%s thermalFluid fixedValue -> %.1f K (diagnostic override)",
                     face, flag)
    basic["name"] = f"{basic.get('name', 'case')}_gif"
    return _fields(cfg)


def main(argv=None):
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-6s %(message)s")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner, _species_mass_totals

    cfg = _configure(load_config(args.config), args)
    runner = SimulationRunner(cfg, LOG)
    runner.mode = "verify"          # no VTK / checkpoint / sampling, like run()
    runner._t_start = time.time()
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()
    if getattr(lb, "chemistry", False):
        lb.mass0_groups = _species_mass_totals(lb)

    os.makedirs(args.out_dir, exist_ok=True)
    frame_dir = os.path.join(args.out_dir, "frames")
    os.makedirs(frame_dir, exist_ok=True)

    dx = float(lb.dx)
    dt = float(lb.dt)
    nr, nz = int(lb.nr), int(lb.nz)
    if args.window is None:
        j0, j1, i0, i1 = 0, nz, 0, nr
        extent = [0.0, nz * dx, 0.0, nr * dx]      # z horizontal, r vertical
    else:
        z0, z1, r0, r1 = (float(v) for v in args.window)
        j0, j1 = max(0, int(z0 / dx)), min(nz, int(-(-z1 // dx)))
        i0, i1 = max(0, int(r0 / dx)), min(nr, int(-(-r1 // dx)))
        extent = [j0 * dx, j1 * dx, i0 * dx, i1 * dx]
    panels = [("T", "T [K]"), ("rho_g", "rho_g [kg/m3]"), ("rho_lat", "rho_L [-]"),
              ("wood", "wood Y [-]"), ("tar", "tar Y [-]"), ("u_z", "u_z [m/s]")]
    fig_w = 12.0
    fig_h = max(2.2, fig_w * (i1 - i0) * dx / max((j1 - j0) * dx, 1e-12) * 1.25)
    frames = []

    def render(step):
        st = _state(lb)
        fig, axes = plt.subplots(2, 3, figsize=(fig_w, fig_h), dpi=110,
                                 constrained_layout=True)
        for ax, (key, label) in zip(axes.ravel(), panels):
            if key in ("wood", "tar"):
                arr = st["species"].get(key)
                label = f"{key} phi [-]"
            else:
                arr = st.get(key)
            if arr is None:
                ax.text(0.5, 0.5, "field absent", ha="center", va="center")
                ax.set_axis_off()
                continue
            arr = np.asarray(arr)[i0:i1, j0:j1]
            # arr is (r, z): rows -> y (r), columns -> x (z); imshow wants
            # exactly that, so no transpose (a transposed array smears the
            # 3-cell sphere over the whole axis and looks like a "band").
            im = ax.imshow(arr, origin="lower", extent=extent, aspect="auto",
                           interpolation="nearest", cmap="inferno")
            ax.set_title(label, fontsize=8)
            ax.tick_params(labelsize=6)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
        fig.suptitle(f"{os.path.basename(args.config)}  step {step}  "
                     f"t = {step * dt:.3f} s   "
                     f"z [{extent[0]:.3f}, {extent[1]:.3f}] m, r < {extent[3]:.3f} m",
                     fontsize=9)
        path = os.path.join(frame_dir, f"frame_{len(frames):04d}.png")
        fig.savefig(path)
        plt.close(fig)
        frames.append(path)
        LOG.info("frame %3d at step %6d: T [%.0f, %.0f] K, rho_g [%.3f, %.3f], "
                 "src max %.2e", len(frames) - 1, step, st["T"].min(), st["T"].max(),
                 st.get("rho_g", st["T"]).min(), st.get("rho_g", st["T"]).max(),
                 float(np.abs(st["drho"]).max()) if st["drho"] is not None else 0.0)

    t0 = time.time()
    for step in range(int(args.steps) + 1):
        if step % args.frame_every == 0 or step == int(args.steps):
            render(step)
        if step == int(args.steps):
            break
        runner._apply_ramps(lb)
        lb.step()
        if args.log_every and step and step % args.log_every == 0:
            st = _state(lb)
            LOG.info("step %6d t=%7.3f s  T=[%.0f,%.0f] K  u_max=%.4g  "
                     "rho=[%.4f,%.4f]  wall %5.1f s", step, step * dt,
                     st["T"].min(), st["T"].max(), float(np.abs(st["u_z"]).max()),
                     st["rho_lat"].min(), st["rho_lat"].max(), time.time() - t0)
        if not np.isfinite(np.asarray(lb.rho.to_numpy())).all():
            LOG.error("step %d: non-finite density, stopping", step)
            break

    gif_path = args.gif or os.path.join(args.out_dir, "ax_pyro_fields.gif")
    imgs = []
    for path in frames:
        im = Image.open(path).convert("RGB")
        imgs.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    duration = max(20, int(1000.0 / max(args.fps, 0.1)))
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:],
                 duration=duration, loop=0, optimize=True)
    meta = {"config": args.config, "steps": int(args.steps), "dt": dt, "dx": dx,
            "hot_ic_K": float(args.hot_ic), "frames": len(frames),
            "pressure_evolution": args.pressure_evolution,
            "projection": args.projection, "gif": gif_path,
            "wall_seconds": time.time() - t0}
    with open(os.path.join(args.out_dir, "gif_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    LOG.info("wrote %s (%d frames, %.1f MB, %.1f s)", gif_path, len(frames),
             os.path.getsize(gif_path) / 1e6, meta["wall_seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
