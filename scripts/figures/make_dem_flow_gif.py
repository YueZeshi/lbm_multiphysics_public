# -*- coding: utf-8 -*-
"""Render a real DEM–LBM coupled flow GIF from per-frame solver state.

Role:
    Drives ``configs/dem_flow_coupled_2d.yaml`` through the LBM runner's private
    phases, steps the fused LBM kernel and the DEM system in the SAME order as
    ``SimulationRunner._run_production`` (lb.step() then dem.step()), and samples
    ``lb.v`` / ``lb.rho`` and ``DEMSystem.pos`` every ``--frame-every`` steps.
    Each sampled frame is rendered as a matplotlib panel (velocity magnitude
    field + particle overlay) and all panels are assembled into one GIF.

    Every image frame comes from a real solver state read back from Taichi
    fields; no static picture is duplicated. Field readback happens once per
    saved frame (not per solver step), so the instrument does not reshape the
    kernel sequence (R34's spirit). The metadata JSON records commit, config
    path, frame count, coupling mode and per-frame diagnostics.

Callers:
    python scripts/figures/make_dem_flow_gif.py            (defaults below)
    python scripts/figures/make_dem_flow_gif.py --config ... --steps ...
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

LOG = logging.getLogger("dem_flow_gif")

DEFAULT_CONFIG = "configs/dem_flow_coupled_2d.yaml"
DEFAULT_GIF = "docs/figures/dem_flow_coupled_2d.gif"
DEFAULT_META = "tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json"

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
    p.add_argument("--frame-every", type=int, default=32,
                   help="steps between sampled frames (default 32)")
    p.add_argument("--gif", default=DEFAULT_GIF)
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--frame-dir", default=None,
                   help="directory for the intermediate PNG frames (default: scratch)")
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--dpi", type=int, default=110)
    p.add_argument("--cmap", default="viridis")
    p.add_argument("--log-every", type=int, default=200)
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


def _state(lb, dem):
    """Sample the fields that the animation shows, from live solver state."""
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)     # (nx, ny, 1, 3)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)  # (nx, ny, 1)
    u_ref = float(lb.dx) / float(lb.dt)                    # LU -> SI velocity
    while v.ndim > 3 and v.shape[2] == 1:
        v = v[:, :, 0, :]
    if v.ndim == 4 and v.shape[-1] == 1:
        v = v[..., 0]
    while rho.ndim > 2 and rho.shape[-1] == 1:
        rho = rho[..., 0]
    speed = np.linalg.norm(v[..., :2], axis=-1) * u_ref
    vort = (np.gradient(v[..., 1], float(lb.dx), axis=0)
            - np.gradient(v[..., 0], float(lb.dx), axis=1)) / float(lb.dt)
    n_active = int(dem.n_active[None])
    pos = np.asarray(dem.pos.to_numpy(), dtype=np.float64)[:n_active]
    rp = np.asarray(dem.radius.to_numpy(), dtype=np.float64)[:n_active]
    return {"speed": speed, "rho": rho, "vort": vort,
            "pos": pos, "radius": rp, "n_active": n_active,
            "u_max_lu": float(np.abs(v).max()),
            "rho_range": (float(rho.min()), float(rho.max()))}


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
    frame_dir = _resolve(ROOT, args.frame_dir or "runs/dem_flow_coupled_2d_frames")

    cfg = _fields(load_config(str(config_path)))
    dt = float(cfg["timeControl"]["DT"])
    steps = int(args.steps) if args.steps is not None else int(round(float(cfg["timeControl"]["endTime"]) / dt))
    frame_every = max(1, int(args.frame_every))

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

    frame_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    frame_rows = []

    # Fixed colour scale across the whole animation, set from a short warm-up
    # (the field is physical, not per-frame normalised): inlet speed in SI.
    inlet_speed = 0.0
    bc = cfg.get("boundaryCondition", {}).get("left", {}).get("flow", {})
    if str(bc.get("type", "")).lower() == "inlet":
        vel = bc.get("velocity") or [0.0, 0.0, 0.0]
        inlet_speed = float(np.linalg.norm(np.asarray(vel, dtype=float)[:2]))
    vmax = max(1e-9, inlet_speed * 1.6)  # headroom for the channel centre peak

    def render(step):
        st = _state(lb, dem)
        fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=args.dpi, constrained_layout=True)
        # lb.v.to_numpy() is (nx, ny, 1, 3); imshow rows are y, columns are x.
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
        ax.set_title(f"{Path(args.config).name} | {mode} coupling | commit {commit}\n"
                     f"step {step}  t = {step * dt:.4f} s   "
                     f"LBM grid {nx}x{ny}, dx = {dx:.2e} m, dt = {dt:.2e} s",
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
        }
        frame_rows.append(row)
        LOG.info("frame %3d @ step %6d: u_max=%.4g LU / %.4g m/s, N=%d, rho=[%.4f, %.4f]",
                 row["frame"], step, row["u_max_lu"], row["u_max_si"],
                 row["n_active"], row["rho_min"], row["rho_max"])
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
        "kind": "dem-flow-coupled-gif",
        "date": "2026-12-02",
        "commit": commit,
        "config": str(config_path.relative_to(ROOT)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "coupling_mode": mode,
        "two_way": bool(coupler.two_way),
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
        "particle_source": "DEMSystem.pos.to_numpy()[:n_active], one readback per saved frame",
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
