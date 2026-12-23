# -*- coding: utf-8 -*-
"""Render a zero-gravity lid-driven-cavity DEM–LBM GIF from real solver state.

Role:
    Drives ``configs/dem_lid_cavity_2d.yaml`` through the LBM runner's private
    phases and steps the fused LBM kernel and the DEM system in the SAME order
    as ``SimulationRunner._run_production`` (lb.step() then dem.step()). Every
    frame is sampled from live Taichi fields (lb.v / lb.rho / DEMSystem.pos) and
    rendered as a velocity-magnitude panel with a particle overlay. Unlike
    ``make_dem_flow_gif.py`` the colour scale is taken from the MOVING LID (the
    ``up`` inlet), not from the ``left`` face, which is a wall in this case.

    The metadata JSON records commit, config SHA, gravity, the lid working
    point, per-frame finite/particle diagnostics and the local fluid↔particle
    velocity alignment, so the companion verification script can check that the
    particles actually follow the vortex rather than merely exist.

Callers:
    python scripts/figures/make_dem_lid_cavity_gif.py
    python scripts/figures/make_dem_lid_cavity_gif.py --steps 20000 --frame-every 1000
"""
import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

# R07: cap every BLAS/OpenMP thread pool before Taichi initialises.
for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TI_CPU_MULTI_THREAD",
):
    os.environ.setdefault(_name, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LOG = logging.getLogger("dem_lid_cavity_gif")

DEFAULT_CONFIG = "configs/dem_lid_cavity_2d.yaml"
DEFAULT_GIF = "docs/figures/dem_lid_cavity_2d.gif"
DEFAULT_META = "tests/docs/experiments/dem_lid_cavity_gif_2026-12-02.json"

CHOSEN_FONT = None
for _font in ("Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"):
    try:
        font_manager.findfont(_font, fallback_to_default=False)
    except Exception:
        continue
    plt.rcParams["font.sans-serif"] = [_font]
    CHOSEN_FONT = _font
    break
plt.rcParams["axes.unicode_minus"] = False


def git_short():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--steps", type=int, default=None,
                   help="solver steps to run (default: endTime/DT from config)")
    p.add_argument("--frame-every", type=int, default=1000,
                   help="steps between sampled frames (default 1000)")
    p.add_argument("--gif", default=DEFAULT_GIF)
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--frame-dir", default=None,
                   help="directory for the intermediate PNG frames (default: scratch)")
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--dpi", type=int, default=110)
    p.add_argument("--cmap", default="viridis")
    p.add_argument("--log-every", type=int, default=2000)
    return p


def _resolve(root, value):
    p = Path(value)
    return p if p.is_absolute() else root / p


def _fields(cfg):
    """Disable file IO: the GIF is the only image product of this case."""
    out = cfg.setdefault("outputControl", {})
    out.setdefault("vtk", {})["interval"] = 1.0e30
    out.setdefault("snapshot", {})["interval"] = 1.0e30
    out.setdefault("checkpoint", {})["enabled"] = False
    if "sampling" in cfg:
        cfg["sampling"]["interval"] = 1.0e30
    return cfg


def _velocity_field(lb):
    """Return (v_xy [nx,ny,2], rho [nx,ny]) in lattice units."""
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    while v.ndim > 3 and v.shape[2] == 1:
        v = v[:, :, 0, :]
    if v.ndim == 4 and v.shape[-1] == 1:
        v = v[..., 0]
    while rho.ndim > 2 and rho.shape[-1] == 1:
        rho = rho[..., 0]
    return v[..., :2], rho


def _state(lb, dem):
    """Sample the fields that the animation shows, from live solver state."""
    vxy, rho = _velocity_field(lb)
    u_ref = float(lb.dx) / float(lb.dt)                    # LU -> SI velocity
    speed = np.linalg.norm(vxy, axis=-1) * u_ref
    n_active = int(dem.n_active[None])
    pos = np.asarray(dem.pos.to_numpy(), dtype=np.float64)[:n_active]
    rp = np.asarray(dem.radius.to_numpy(), dtype=np.float64)[:n_active]
    return {"speed": speed, "rho": rho, "vxy": vxy, "u_ref": u_ref,
            "pos": pos, "radius": rp, "n_active": n_active,
            "u_max_lu": float(np.abs(vxy).max()),
            "rho_range": (float(rho.min()), float(rho.max()))}


def _particle_probe(st, lb, origin):
    """Particle displacement and local fluid↔particle velocity alignment.

    Nearest-cell sampling of lb.v is the same readback口径 used by the drag
    kernel, so this is a measurement, not a second solver. Returns SI values.
    """
    pos, vel = st["pos"], st["vel"]
    n = pos.shape[0]
    if not n:
        return {"particle_mean_xy_m": [None, None], "particle_mean_vxy_si": [None, None],
                "particle_max_disp_m": None, "align_cos_mean": None,
                "align_frac_positive": None, "align_pairs": 0}
    disp = float(np.linalg.norm(pos - origin[:n], axis=1).max())
    if vel.shape[0] < n:
        vel = np.pad(vel, ((0, n - vel.shape[0]), (0, 0)))
    pf = vel[:n]
    nx, ny = int(lb.nx), int(lb.ny)
    dx = float(lb.dx)
    ix = np.clip(np.rint(pos[:, 0] / dx).astype(int), 0, nx - 1)
    iy = np.clip(np.rint(pos[:, 1] / dx).astype(int), 0, ny - 1)
    vf = st["vxy"][ix, iy] * st["u_ref"]
    sp = np.linalg.norm(pf, axis=1)
    sf = np.linalg.norm(vf, axis=1)
    ok = (sp > 1e-9) & (sf > 1e-9)
    cos = np.zeros(n)
    cos[ok] = np.sum(pf[ok] * vf[ok], axis=1) / (sp[ok] * sf[ok])
    npairs = int(ok.sum())
    return {
        "particle_mean_xy_m": [round(float(pos[:, 0].mean()), 8),
                               round(float(pos[:, 1].mean()), 8)],
        "particle_mean_vxy_si": [round(float(pf[:, 0].mean()), 8),
                                 round(float(pf[:, 1].mean()), 8)],
        "particle_max_disp_m": round(disp, 8),
        "align_cos_mean": round(float(cos[ok].mean()), 6) if npairs else None,
        "align_frac_positive": round(float((cos[ok] > 0).mean()), 6) if npairs else None,
        "align_pairs": npairs,
    }


def _lid_speed(cfg):
    """Lid velocity in SI, taken from the moving (inlet) face(s)."""
    speeds = []
    for face, block in cfg.get("boundaryCondition", {}).items():
        bc = (block or {}).get("flow", {})
        if str(bc.get("type", "")).lower() == "inlet":
            vel = bc.get("velocity") or [0.0, 0.0, 0.0]
            speeds.append(float(np.linalg.norm(np.asarray(vel, dtype=float)[:2])))
    return max(speeds) if speeds else 0.0


def main(argv=None):
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-6s %(message)s")

    from PIL import Image
    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner

    config_path = _resolve(ROOT, args.config)
    gif_path = _resolve(ROOT, args.gif)
    meta_path = _resolve(ROOT, args.meta)
    frame_dir = _resolve(ROOT, args.frame_dir or "runs/dem_lid_cavity_2d_frames")

    cfg = _fields(load_config(str(config_path)))
    dt = float(cfg["timeControl"]["DT"])
    steps = int(args.steps) if args.steps is not None else int(round(float(cfg["timeControl"]["endTime"]) / dt))
    frame_every = max(1, int(args.frame_every))
    lid_speed = _lid_speed(cfg)
    gravity = [float(x) for x in cfg["demModel"]["gravity"]]
    if any(abs(g) > 0.0 for g in gravity):
        raise RuntimeError(f"this case must be zero-gravity, got demModel.gravity={gravity}")
    if lid_speed <= 0.0:
        raise RuntimeError("no inlet face carries a lid velocity; check boundaryCondition")

    runner = SimulationRunner(cfg, LOG)
    runner.mode = "verify"          # no VTK / checkpoint / sampling
    runner._t_start = time.time()
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    dem = runner.dem
    if dem is None:
        raise RuntimeError("config has no demModel / DEM coupler was not attached")
    lb.init_simulation()
    coupler = dem._coupler
    mode = str(coupler.mode)
    if mode == "off" or not bool(coupler.coupled):
        raise RuntimeError(f"expected a coupled demModel.coupling.mode, got {mode!r}")

    nx, ny = int(lb.nx), int(lb.ny)
    dx, dt_lb = float(lb.dx), float(lb.dt)
    if abs(float(dem.dt) - dt_lb) > 1e-12 * max(abs(dem.dt), abs(dt_lb)):
        raise RuntimeError("DEM/LBM dt mismatch")
    if abs(dt_lb - dt) > 1e-12 * max(abs(dt_lb), abs(dt)):
        raise RuntimeError("config DT and solver dt mismatch")
    lx, ly = nx * dx, ny * dx
    extent = [0.0, lx, 0.0, ly]
    commit = git_short()
    u_lid_lu = lid_speed * dt_lb / dx
    nu_si = float(cfg["flowProperties"]["viscosity"]["value"])
    tau_lbm = 3.0 * nu_si * dt_lb / (dx * dx) + 0.5
    rho_f = float(cfg["demModel"]["coupling"]["fluidDensity"])
    radius = float(cfg["demModel"]["injection"][0]["radius"]["max"])
    rho_p = float(cfg["demModel"]["material"]["density"])
    tau_v = rho_p * radius / (6.0 * rho_f * nu_si)  # response time of this 2-D drag law
    vmax = max(1e-9, lid_speed * 1.6)

    frame_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    frame_rows = []
    origin = None

    def render(step):
        nonlocal origin
        st = _state(lb, dem)
        st["vel"] = np.asarray(dem.vel.to_numpy(), dtype=np.float64)[:st["n_active"]]
        if origin is None:
            origin = st["pos"].copy()
        probe = _particle_probe(st, lb, origin)
        fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=args.dpi, constrained_layout=True)
        im = ax.imshow(st["speed"].T, origin="lower", extent=extent, aspect="auto",
                       interpolation="nearest", cmap=args.cmap, vmin=0.0, vmax=vmax)
        if st["pos"].shape[0]:
            px = np.clip(st["pos"][:, 0], 0.0, lx)
            py = np.clip(st["pos"][:, 1], 0.0, ly)
            pr_px = np.maximum(st["radius"] / dx, 1.0) * (fig.get_size_inches()[1] * args.dpi / ny)
            ax.scatter(px, py, s=np.clip(pr_px * 12.0, 12.0, 260.0),
                       facecolors="#ffffff", edgecolors="#111111", linewidths=0.5,
                       label=f"DEM particles (N={st['n_active']})", zorder=3)
            ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label("|u| (m/s)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"{Path(args.config).name} | gravity=0 | {mode} coupling | commit {commit}\n"
                     f"step {step}  t = {step * dt:.4f} s   "
                     f"lid = {lid_speed:.3g} m/s, grid {nx}x{ny}, tau_lbm = {tau_lbm:.3f}",
                     fontsize=9)
        png = frame_dir / f"frame_{len(frames):04d}.png"
        fig.savefig(png)
        plt.close(fig)
        frames.append(png)
        row = {
            "frame": len(frames) - 1,
            "step": step,
            "time_s": step * dt,
            "dem_time_s": float(dem.time[None]),
            "n_active": st["n_active"],
            "u_max_lu": st["u_max_lu"],
            "u_max_si": st["u_max_lu"] * dx / dt_lb,
            "rho_min": st["rho_range"][0],
            "rho_max": st["rho_range"][1],
            "speed_field_min_si": float(st["speed"].min()),
            "speed_field_max_si": float(st["speed"].max()),
            "finite": bool(np.isfinite(st["speed"]).all() and np.isfinite(st["rho"]).all()),
            "image": str(png.relative_to(ROOT)).replace("\\", "/"),
            **probe,
        }
        frame_rows.append(row)
        LOG.info("frame %3d @ step %6d: u_max=%.4g LU, N=%d, disp=%.3g m, cos=%.3f (%d pairs)",
                 row["frame"], step, row["u_max_lu"], row["n_active"],
                 row["particle_max_disp_m"] or 0.0,
                 row["align_cos_mean"] if row["align_cos_mean"] is not None else float("nan"),
                 row["align_pairs"])
        return row

    t0 = time.time()
    for step in range(steps + 1):
        if step % frame_every == 0 or step == steps:
            render(step)
        if step == steps:
            break
        runner._apply_ramps(lb)
        lb.step()
        dem.step()
        if args.log_every and step and step % args.log_every == 0:
            st = _state(lb, dem)
            LOG.info("step %6d t=%7.4f s  u_max=%.4g LU  N=%d  rho=[%.4f,%.4f]",
                     step, step * dt, st["u_max_lu"], st["n_active"],
                     st["rho_range"][0], st["rho_range"][1])
        if not np.isfinite(np.asarray(lb.v.to_numpy())).all():
            raise RuntimeError(f"non-finite velocity at step {step}; aborting GIF")

    if len(frames) < 2:
        raise RuntimeError("fewer than two frames rendered; cannot build a GIF")

    imgs = []
    for png in frames:
        with Image.open(png) as im:
            imgs.append(im.convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    duration = max(20, int(round(1000.0 / max(args.fps, 0.1))))
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:],
                 duration=duration, loop=0, optimize=True)

    impulse = float(coupler.exchange_impulse_si()) if hasattr(coupler, "exchange_impulse_si") else None
    floor = float(coupler.impulse_floor()) if hasattr(coupler, "impulse_floor") else None
    meta = {
        "kind": "dem-lid-cavity-zero-g-gif",
        "date": "2026-12-02",
        "commit": commit,
        "config": str(config_path.relative_to(ROOT)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "coupling_mode": mode,
        "two_way": bool(coupler.two_way),
        "gravity_si": gravity,
        "lid_speed_si": lid_speed,
        "u_lid_lu": u_lid_lu,
        "nu_si": nu_si,
        "tau_lbm": tau_lbm,
        "particle_response_time_s": tau_v,
        "run_time_over_tau": steps * dt / tau_v,
        "dem_dt_s": float(dem.dt),
        "lbm_dt_s": dt_lb,
        "dx_m": dx,
        "grid": [nx, ny],
        "steps": steps,
        "frame_every": frame_every,
        "frames": len(frames),
        "fps": args.fps,
        "colour_scale_si": [0.0, vmax],
        "colormap": args.cmap,
        "gif": str(gif_path.relative_to(ROOT)).replace("\\", "/"),
        "gif_sha256": _sha256(gif_path),
        "gif_bytes": int(gif_path.stat().st_size),
        "field_source": "lb.v.to_numpy() [LU->SI via dx/dt], one readback per saved frame",
        "particle_source": "DEMSystem.pos/vel.to_numpy()[:n_active], one readback per saved frame",
        "step_order": "lb.step(); dem.step() (same as SimulationRunner._run_production)",
        "exchange_impulse_si": impulse,
        "impulse_floor_si": floor,
        "wall_seconds": time.time() - t0,
        "frame_table": frame_rows,
        "all_frames_finite": all(r["finite"] for r in frame_rows),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    LOG.info("wrote %s (%d frames, %.2f MB) and %s",
             gif_path, len(frames), gif_path.stat().st_size / 1e6, meta_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
