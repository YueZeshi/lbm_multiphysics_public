# -*- coding: utf-8 -*-
"""Independently verify the zero-gravity lid-driven-cavity GIF evidence.

Role:
    Reads the delivered GIF + metadata JSON, checks frame count/size/content and
    JSON↔GIF consistency, then runs short live solver probes from the SAME config:
    a coupled arm (the vortex drags particles), a ``mode=off`` control (no fluid),
    and a gravity-restored negative control (particles settle). The report is
    JSON under tests/docs/experiments/ and is fully regenerable by this script.

Callers:
    python scripts/experiments/verify_dem_lid_cavity_gif.py
    python scripts/experiments/verify_dem_lid_cavity_gif.py --probe-steps 4000
"""
import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TI_CPU_MULTI_THREAD",
):
    os.environ.setdefault(_name, "1")

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LOG = logging.getLogger("verify_dem_lid_gif")

DEFAULT_CONFIG = "configs/dem_lid_cavity_2d.yaml"
DEFAULT_GIF = "docs/figures/dem_lid_cavity_2d.gif"
DEFAULT_META = "tests/docs/experiments/dem_lid_cavity_gif_2026-12-02.json"
DEFAULT_OUT = "tests/docs/experiments/dem_lid_cavity_verify_2026-12-02.json"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(root, value):
    p = Path(value)
    return p if p.is_absolute() else root / p


def check_gif(gif_path, picks=3):
    with Image.open(gif_path) as im:
        n = int(im.n_frames)
        size = tuple(int(x) for x in im.size)
        fmt = str(im.format)
        indices = sorted(set([0, n // 2, n - 1][:max(1, picks)]))
        frames = {}
        for i in indices:
            im.seek(i)
            rgb = np.asarray(im.convert("RGB"))
            white = int(np.all(rgb > 245, axis=2).sum())
            lum = rgb.astype(np.float64).mean(axis=2)
            frames[str(i)] = {
                "white_px": white,
                "lum_std": round(float(lum.std()), 3),
                "distinct_lum_bins8": int(np.unique((lum // 8).astype(int)).size),
            }
    return {"format": fmt, "n_frames": n, "size_px": list(size),
            "sampled_frames": frames}


def check_json(meta_path, gif_path, config_path, gif_info):
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    rows = meta.get("frame_table", [])
    steps = [int(r["step"]) for r in rows]
    expected = list(range(0, int(meta["steps"]), int(meta["frame_every"]))) + [int(meta["steps"])]
    cos = [r.get("align_cos_mean") for r in rows if r.get("align_cos_mean") is not None]
    disp = [float(r.get("particle_max_disp_m") or 0.0) for r in rows]
    n_active = sorted(set(int(r["n_active"]) for r in rows))
    dx_m = float(meta["dx_m"])
    lx_m = int(meta["grid"][0]) * dx_m
    scale_hi = float(meta["colour_scale_si"][1])
    lid = float(meta["lid_speed_si"])
    checks = {
        "gif_sha256_matches_file": meta.get("gif_sha256") == _sha256(gif_path),
        "config_sha256_matches_file": meta.get("config_sha256") == _sha256(config_path),
        "frames_field_matches_gif": int(meta.get("frames", -1)) == gif_info["n_frames"],
        "frame_table_len_matches": len(rows) == int(meta.get("frames", -1)),
        "frame_steps_contiguous": steps == expected,
        "all_frames_finite": bool(meta.get("all_frames_finite")) and all(bool(r["finite"]) for r in rows),
        "coupling_non_off": str(meta.get("coupling_mode", "off")).lower() != "off",
        "one_way_ledger_zero": (not bool(meta.get("two_way")))
        and abs(float(meta.get("exchange_impulse_si", -1.0))) == 0.0,
        "img_paths_recorded": all(bool(r.get("image")) for r in rows),
        "gravity_is_exactly_zero": all(float(g) == 0.0 for g in meta.get("gravity_si", [1.0])),
        "colour_scale_from_lid": abs(scale_hi - 1.6 * lid) <= 1e-9 * max(1.0, lid),
        "speeds_inside_fixed_scale": all(float(r["speed_field_max_si"]) <= scale_hi * 1.001 for r in rows),
        "some_frame_needs_headroom": any(float(r["speed_field_max_si"]) >= 0.5 * scale_hi for r in rows),
        "n_active_conserved": len(n_active) == 1 and n_active[0] > 0,
        "particle_disp_exceeds_5pct_box": max(disp) > 0.05 * lx_m,
        "align_cos_mean_positive": bool(cos) and float(np.mean(cos)) > 0.5,
        "align_positive_fraction": bool(cos) and all(
            float(r["align_frac_positive"]) > 0.6 for r in rows
            if r.get("align_frac_positive") is not None),
        "nonzero_frames_have_pairs": any(int(r.get("align_pairs", 0)) > 0 for r in rows),
    }
    u = [float(r["u_max_si"]) for r in rows]
    rmin = min(float(r["rho_min"]) for r in rows)
    rmax = max(float(r["rho_max"]) for r in rows)
    readings = {
        "n_active_set": n_active,
        "u_max_si_range": [round(min(u), 6), round(max(u), 6)],
        "rho_range": [round(rmin, 6), round(rmax, 6)],
        "coupling_mode": meta.get("coupling_mode"),
        "two_way": meta.get("two_way"),
        "gravity_si": meta.get("gravity_si"),
        "lid_speed_si": lid,
        "u_lid_lu": meta.get("u_lid_lu"),
        "tau_lbm": meta.get("tau_lbm"),
        "particle_response_time_s": meta.get("particle_response_time_s"),
        "run_time_over_tau": meta.get("run_time_over_tau"),
        "max_particle_disp_m": max(disp),
        "disp_over_box": round(max(disp) / lx_m, 6),
        "align_cos_mean": round(float(np.mean(cos)), 6) if cos else None,
        "steps": meta.get("steps"),
        "frame_every": meta.get("frame_every"),
    }
    return {"checks": checks, "readings": readings, "meta": meta}


def _live_probe(config_path, probe_steps, *, zero_injection=True,
                mode_override=None, gravity_override=None, lid_zero=False):
    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner

    cfg = load_config(str(config_path))
    if zero_injection:
        for inj in cfg.get("demModel", {}).get("injection", []):
            inj["velocity"] = [0.0, 0.0]
    if mode_override is not None:
        cfg["demModel"]["coupling"]["mode"] = mode_override
    if gravity_override is not None:
        cfg["demModel"]["gravity"] = list(gravity_override)
    if lid_zero:
        up = cfg.setdefault("boundaryCondition", {}).get("up", {}).get("flow", {})
        if str(up.get("type", "")).lower() == "inlet":
            up["velocity"] = [0.0, 0.0, 0.0]
    out = cfg.setdefault("outputControl", {})
    out.setdefault("vtk", {})["interval"] = 1.0e30
    out.setdefault("snapshot", {})["interval"] = 1.0e30
    out.setdefault("checkpoint", {})["enabled"] = False

    runner = SimulationRunner(cfg, LOG)
    runner.mode = "verify"
    runner._t_start = time.time()
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    dem = runner.dem
    if dem is None:
        raise RuntimeError("no DEM system attached")
    lb.init_simulation()
    coupler = dem._coupler

    def sample():
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        while v.ndim > 3 and v.shape[2] == 1:
            v = v[:, :, 0, :]
        if v.ndim == 4 and v.shape[-1] == 1:
            v = v[..., 0]
        speed = np.linalg.norm(v[..., :2], axis=-1) * (float(lb.dx) / float(lb.dt))
        n = int(dem.n_active[None])
        pos = np.asarray(dem.pos.to_numpy(), dtype=np.float64)[:n]
        vel = np.asarray(dem.vel.to_numpy(), dtype=np.float64)[:n]
        impulse = float(coupler.exchange_impulse_si()) if hasattr(coupler, "exchange_impulse_si") else 0.0
        return {
            "n": n,
            "field_speed_mean_si": round(float(speed.mean()), 8),
            "field_speed_std_si": round(float(speed.std()), 8),
            "field_speed_max_si": round(float(speed.max()), 8),
            "particle_mean_x_m": round(float(pos[:, 0].mean()), 8) if n else None,
            "particle_mean_y_m": round(float(pos[:, 1].mean()), 8) if n else None,
            "particle_mean_vx_si": round(float(vel[:, 0].mean()), 8) if n else None,
            "particle_mean_vy_si": round(float(vel[:, 1].mean()), 8) if n else None,
            "exchange_impulse_si": impulse,
        }

    start = sample()
    for step in range(probe_steps):
        runner._apply_ramps(lb)
        lb.step()
        dem.step()
    end = sample()
    return {"mode": str(getattr(coupler, "mode", "off")),
            "two_way": bool(getattr(coupler, "two_way", False)),
            "gravity": list(cfg["demModel"]["gravity"]),
            "steps": probe_steps, "start": start, "end": end}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--gif", default=DEFAULT_GIF)
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--probe-steps", type=int, default=4000)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-6s %(message)s")

    config_path = _resolve(ROOT, args.config)
    gif_path = _resolve(ROOT, args.gif)
    meta_path = _resolve(ROOT, args.meta)
    out_path = _resolve(ROOT, args.out)

    gif_info = check_gif(gif_path)
    json_info = check_json(meta_path, gif_path, config_path, gif_info)
    coupled = _live_probe(config_path, args.probe_steps)
    control = _live_probe(config_path, args.probe_steps, mode_override="off")
    gravity_contrast = _live_probe(config_path, args.probe_steps,
                                   gravity_override=[0.0, -9.81], lid_zero=True)

    # Zero-gravity follow-the-vortex verdict. The floor only detects the
    # mechanism (f64 Taichi fields give ~1e-18 noise); the actual magnitudes
    # are reported in `readings` so no quantitative Stokes claim is implied.
    floor = 1e-9
    # In this cavity the seed sits on the counter-flow (left) side of the
    # vortex, so the acquired vx is NEGATIVE. The falsifiable claim is that the
    # coupled particles acquire a non-zero velocity aligned with the local
    # fluid, not that they move in +x (which was the through-channel case).
    v_coupled = float(np.hypot(coupled["end"]["particle_mean_vx_si"] or 0.0,
                               coupled["end"]["particle_mean_vy_si"] or 0.0))
    v_control = float(np.hypot(control["end"]["particle_mean_vx_si"] or 0.0,
                               control["end"]["particle_mean_vy_si"] or 0.0))
    dy_grav = (gravity_contrast["end"]["particle_mean_y_m"] or 0.0) - (gravity_contrast["start"]["particle_mean_y_m"] or 0.0)
    drag_checks = {
        "coupled_particle_gains_speed": v_coupled > floor,
        "coupled_drag_exceeds_control": v_coupled > v_control + floor,
        "coupled_flow_field_non_uniform": coupled["end"]["field_speed_std_si"] > 1e-4,
        "one_way_no_reaction_impulse": abs(coupled["end"]["exchange_impulse_si"]) == 0.0,
        "control_has_no_fluid_drag": v_control <= floor,
        "gravity_negative_control_settles": dy_grav < -1e-5,
    }
    readings = {
        "coupled_particle_speed_si": round(v_coupled, 9),
        "coupled_particle_mean_vx_si": coupled["end"]["particle_mean_vx_si"],
        "control_particle_speed_si": round(v_control, 9),
        "gravity_contrast_dy_m": round(dy_grav, 9),
        "coupled_field_speed_std_si": coupled["end"]["field_speed_std_si"],
        "control_field_speed_std_si": control["end"]["field_speed_std_si"],
        "coupled_exchange_impulse_si": coupled["end"]["exchange_impulse_si"],
        "note": (
            "verdict is a mechanism check: zero gravity + zero injection velocity "
            "+ coupled arm gains tangential velocity while the off arm stays at "
            "machine zero. No quantitative Stokes agreement is claimed."
        ),
    }
    verdict = all(json_info["checks"].values()) and all(drag_checks.values())
    report = {
        "kind": "dem-lid-cavity-zero-g-gif-verification",
        "verdict": "PASS" if verdict else "FAIL",
        "config": str(config_path.relative_to(ROOT)).replace("\\", "/"),
        "gif": str(gif_path.relative_to(ROOT)).replace("\\", "/"),
        "meta": str(meta_path.relative_to(ROOT)).replace("\\", "/"),
        "gif_info": gif_info,
        "json_checks": json_info["checks"],
        "json_readings": json_info["readings"],
        "drag_checks": drag_checks,
        "drag_readings": readings,
        "live_probes": {"coupled": coupled, "control_off": control,
                        "gravity_negative_control": gravity_contrast},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    LOG.info("verdict=%s -> %s", report["verdict"], out_path)
    return 0 if verdict else 2


if __name__ == "__main__":
    sys.exit(main())
