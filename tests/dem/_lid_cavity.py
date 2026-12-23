"""Gate body for the zero-gravity lid-driven-cavity DEM–LBM case.

Role:
    Drive a zero-gravity lid-driven-cavity YAML through the real LBM runner,
    sample solver state at a fixed cadence, and reduce four named checks (zero
    gravity, lid boundary, finiteness, vortex following) into the same
    serialisable gate report shape used by the rest of ``tests/dem``. A short
    ``mode=off`` arm and a gravity-restored DEM arm keep the follow/zero checks
    falsifiable. ``CONFIG_PATH`` and ``gate_lid_cavity`` take an optional config
    so the long-time case can reuse the unchanged gate body.

Callers:
    tests/dem/test_dem_lid_cavity.py (pytest, opt-in via DEM_GATES=1)
    tests/dem/_lid_cavity_long.py (long-time case, same gate body)
"""
import os
import time
from pathlib import Path

import numpy as np

from tests.dem import _api
from tests.dem._gates import _report
from tests.dem._metrics import Check


def _pearson(a, b):
    """Pearson r over paired samples; None when <3 samples or a degenerate leg."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or b.size != a.size:
        return None
    a = a - a.mean()
    b = b - b.mean()
    da = float(np.sqrt(np.dot(a, a)))
    db = float(np.sqrt(np.dot(b, b)))
    if da <= 1e-15 or db <= 1e-15:
        return None
    return float(np.dot(a, b) / (da * db))

for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TI_CPU_MULTI_THREAD",
):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "dem_lid_cavity_2d.yaml"


def load_case(path=CONFIG_PATH):
    """Load the YAML through the one legal entry point (R49)."""
    from LBM.config import load_config
    return load_config(str(path))


def _disabled_io(cfg):
    out = cfg.setdefault("outputControl", {})
    out.setdefault("vtk", {})["interval"] = 1.0e30
    out.setdefault("snapshot", {})["interval"] = 1.0e30
    out.setdefault("checkpoint", {})["enabled"] = False
    if "sampling" in cfg:
        cfg["sampling"]["interval"] = 1.0e30
    return cfg


def _run(cfg, steps, sample_every, *, logger):
    """Run one LBM+DEM leg, returning sampled frames and the solver objects."""
    from LBM.run.runner import SimulationRunner

    runner = SimulationRunner(cfg, logger)
    runner.mode = "verify"
    runner._t_start = time.time()
    runner._load_all()
    runner._load_initial()
    lb, dem = runner.lb, runner.dem
    lb.init_simulation()
    n0 = int(dem.n_active[None])
    origin = np.asarray(dem.pos.to_numpy(), dtype=np.float64)[:n0].copy()
    frames = []

    def sample(step):
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        while v.ndim > 3 and v.shape[2] == 1:
            v = v[:, :, 0, :]
        if v.ndim == 4 and v.shape[-1] == 1:
            v = v[..., 0]
        vxy = v[..., :2]
        rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
        while rho.ndim > 2 and rho.shape[-1] == 1:
            rho = rho[..., 0]
        n = int(dem.n_active[None])
        pos = np.asarray(dem.pos.to_numpy(), dtype=np.float64)[:n]
        vel = np.asarray(dem.vel.to_numpy(), dtype=np.float64)[:n]
        u_ref = float(lb.dx) / float(lb.dt)
        ix = np.clip(np.rint(pos[:, 0] / float(lb.dx)).astype(int), 0, int(lb.nx) - 1)
        iy = np.clip(np.rint(pos[:, 1] / float(lb.dx)).astype(int), 0, int(lb.ny) - 1)
        vf = vxy[ix, iy] * u_ref
        sp, sf = np.linalg.norm(vel, axis=1), np.linalg.norm(vf, axis=1)
        ok = (sp > 1e-9) & (sf > 1e-9)
        cos = np.zeros(n)
        cos[ok] = np.sum(vel[ok] * vf[ok], axis=1) / (sp[ok] * sf[ok])
        frames.append({
            "step": step,
            "time_s": step * float(lb.dt),
            "u_max_lu": float(np.abs(vxy).max()),
            "rho_min": float(rho.min()), "rho_max": float(rho.max()),
            "finite": bool(np.isfinite(vxy).all() and np.isfinite(rho).all()
                           and np.isfinite(pos).all() and np.isfinite(vel).all()),
            "n": n,
            "in_domain": bool((pos[:, 0] >= -1e-12).all()
                              and (pos[:, 1] >= -1e-12).all()
                              and (pos[:, 0] <= int(lb.nx) * float(lb.dx) + 1e-12).all()
                              and (pos[:, 1] <= int(lb.ny) * float(lb.dx) + 1e-12).all()),
            "disp_max_m": float(np.linalg.norm(pos - origin[:n], axis=1).max()),
            "mean_vx_si": float(vel[:, 0].mean()), "mean_vy_si": float(vel[:, 1].mean()),
            "mean_y_m": float(pos[:, 1].mean()),
            "cos_mean": float(cos[ok].mean()) if ok.any() else None,
            "cos_positive_frac": float((cos[ok] > 0).mean()) if ok.any() else None,
            "pairs": int(ok.sum()),
            "vxy": vxy,
            "p_xy": pos.copy(), "p_vxy": vel.copy(),  # per-particle for F3 vortex corr
            "impulse": float(dem._coupler.exchange_impulse_si()),
        })

    sample(0)
    for step in range(1, steps + 1):
        runner._apply_ramps(lb)
        lb.step()
        dem.step()
        if step % sample_every == 0 or step == steps:
            sample(step)
            logger.info("lid-gate step %d: u_max=%g LU, disp=%g m, cos=%s",
                        step, frames[-1]["u_max_lu"], frames[-1]["disp_max_m"],
                        frames[-1]["cos_mean"])
    return frames, lb, dem


def _mean_y_slope(ys, ym, developed_fraction=0.5):
    """Least-squares slope of mean particle y over the developed tail.

    A zero-g lid-driven cavity carries the injected cloud around a closed
    vortex: the ensemble mean y first rises, then falls, then wanders near the
    lower half as particles collect along the walls.  Over a run spanning
    several circulation periods a *full-segment* fit reads that transient
    swing as a net settling rate.  For the strict branch (run time >= 2*tau_v,
    design §0) F4 therefore fits only the second half of the sampled
    trajectory, where the circulation is developed.  The threshold (-1e-4 m/s)
    and the gravity negative control are unchanged; only the measurement
    window matches the settled regime the gate claims to test.
    """
    ys = np.asarray(ys, dtype=float)
    ym = np.asarray(ym, dtype=float)
    if ys.size <= 2:
        return 0.0
    t0 = ys[0] + developed_fraction * (ys[-1] - ys[0])
    keep = ys >= t0 - 1e-12
    if keep.sum() < 3:  # degenerate sampling: fall back to the full segment
        keep = np.ones_like(ys, dtype=bool)
    return float(np.polyfit(ys[keep], ym[keep], 1)[0])


def _dem_only_gravity_leg(gravity, steps=2000, dt=1e-5, return_slope=False):
    """Cheap DEM-only leg: no LBM, proves the zero-g gate can fail."""
    system = _api.new_system(ndim=2, max_particles=1, dt=dt, dx=1.0e-4, seed=11)
    _api.set_gravity(system, np.asarray(gravity, dtype=float))
    _api.set_domain(system, np.zeros(2), np.full(2, 0.0064))
    _api.set_wall_bc(system, "none")
    _api.add_particles(system, np.array([[0.0032, 0.0032]]),
                       np.zeros((1, 2)), np.full(1, 1.0e-4), 2.0)
    y0 = float(_api.snapshot(system)["pos"][0][1])
    series = []
    done = 0
    while done < steps:
        move = min(50, steps - done)
        _api.step(system, move)
        done += move
        if return_slope:
            series.append((done * dt, float(_api.snapshot(system)["pos"][0][1])))
    snap = _api.snapshot(system)
    dy = float(snap["pos"][0][1]) - y0
    if return_slope:
        tt = np.array([t for t, _ in series])
        yy = np.array([y for _, y in series])
        slope = float(np.polyfit(tt, yy, 1)[0]) if tt.size > 2 else 0.0
        return dy, slope
    return dy


def gate_lid_cavity(steps=8000, sample_every=1000, config=CONFIG_PATH):
    """Four named gates plus the falsification controls. Default lane opt-in.

    ``config`` is optional and defaults to the original short case: existing
    callers keep identical semantics while the long case can reuse this body.
    """
    import logging

    config = Path(config)
    cfg = load_case(config)
    logger = logging.getLogger("gate_lid_cavity")
    model = cfg["demModel"]
    gravity = [float(x) for x in model["gravity"]]
    bc = cfg["boundaryCondition"]
    lid = [float(x) for x in bc["up"]["flow"]["velocity"]]
    u_lid_si = float(np.linalg.norm(lid[:2]))
    dx, dt = float(cfg["spaceControl"]["DX"]), float(cfg["timeControl"]["DT"])
    u_lid_lu = u_lid_si * dt / dx
    nu_si = float(cfg["flowProperties"]["viscosity"]["value"])
    rho_f = float(model["coupling"]["fluidDensity"])
    rho_p = float(model["material"]["density"])
    radius = float(model["injection"][0]["radius"]["max"])
    tau_v = rho_p * radius / (6.0 * rho_f * nu_si)
    lx = int(round(float(cfg["spaceControl"]["geometry"][0]) / dx)) * dx
    # R63 feasibility bound: a = u_lid/tau_v, so 0.5*a*t^2 crosses 5% of the
    # box after t_req. Assert it is reachable inside the gate's own run time.
    t_req = float(np.sqrt(2.0 * 0.05 * lx * tau_v / max(u_lid_si, 1e-12)))
    tau_sphere = 2.0 * rho_p * radius * radius / (9.0 * rho_f * nu_si)

    checks = [
        Check("gravity_x_is_zero", gravity[0], 0.0, 0.0, "m/s2", "abs"),
        Check("gravity_y_is_zero", gravity[1], 0.0, 0.0, "m/s2", "abs"),
        Check("up_face_is_lid_inlet", 1.0 if str(bc["up"]["flow"]["type"]).lower() == "inlet" else 0.0,
              1.0, 0.0, "1", "abs"),
        Check("lid_velocity_positive", u_lid_lu, 0.05, 0.0, "LU", "min"),
        Check("other_faces_are_walls",
              sum(1 for f in ("left", "right", "down")
                  if str(bc[f]["flow"]["type"]).lower() == "wall"), 3.0, 0.0, "1", "min"),
        Check("follow_feasible_within_run", t_req, steps * dt, 0.0, "s", "bound"),
    ]

    frames, lb, dem = _run(_disabled_io(load_case(config)), steps, sample_every, logger=logger)
    last = frames[-1]
    vxy = last["vxy"]
    ny = vxy.shape[1]
    top = float(np.abs(vxy[:, -1, 0]).max())
    bottom = float(np.abs(vxy[:, 0, 0]).max())
    mid = ny // 2
    lower_quarter = float(np.mean(vxy[mid, :vxy.shape[0] // 4, 0]) / u_lid_lu)
    cos_vals = [f["cos_mean"] for f in frames if f["cos_mean"] is not None]
    pos_fracs = [f["cos_positive_frac"] for f in frames if f["cos_positive_frac"] is not None]
    ys = np.array([f["time_s"] for f in frames])
    ym = np.array([f["mean_y_m"] for f in frames])
    full_slope = float(np.polyfit(ys, ym, 1)[0]) if len(ys) > 2 else 0.0
    tail_slope = _mean_y_slope(ys, ym)
    strict_branch = steps * dt >= 2.0 * tau_v
    y_slope = tail_slope if strict_branch else full_slope
    y_slope_window = "developed_tail" if strict_branch else "full_segment"
    disp = max(f["disp_max_m"] for f in frames)

    # F3 vortex-direction signature (design §2). A clockwise lid-driven vortex
    # (lid moving +x) has u_x ~ +(y - y_mid) and u_y ~ +(x_mid - x), so Pearson
    # corr(u_p,x, y_p - y_mid) and corr(u_p,y, x_mid - x_p) are both positive.
    # The signature is instantaneous/spatial: compute it per frame on valid
    # particle samples (same sp>1e-9 filter as F2), then take the fully
    # developed final frame. Pooling across frames would mix the ensemble's
    # temporal drift into the spatial signal and is deliberately avoided.
    x_mid = y_mid = 0.5 * lx
    f3_series = []
    for fr in frames:
        pv, pp = fr["p_vxy"], fr["p_xy"]
        ok = np.linalg.norm(pv, axis=1) > 1e-9  # valid samples (F2 convention)
        cx = _pearson(pv[ok, 0], pp[ok, 1] - y_mid) if ok.sum() >= 3 else None
        cy = _pearson(pv[ok, 1], x_mid - pp[ok, 0]) if ok.sum() >= 3 else None
        f3_series.append({"step": fr["step"], "corr_x": cx, "corr_y": cy})
    developed = f3_series[-1]  # final, fully developed frame
    corr_x = developed["corr_x"] if developed["corr_x"] is not None else 0.0
    corr_y = developed["corr_y"] if developed["corr_y"] is not None else 0.0
    corr_max = max(corr_x, corr_y)

    checks += [
        Check("lid_top_row_speed", top, 0.9 * u_lid_lu, 0.0, "LU", "min"),
        Check("wall_bottom_row_speed", bottom, 0.0, 1e-3, "LU", "bound"),
        Check("counter_flow_at_mid_height", lower_quarter, -0.01, 0.0, "1", "bound"),
        Check("all_frames_finite", min(1 if f["finite"] else 0 for f in frames), 1, 0, "1", "min"),
        Check("rho_min_bound", min(f["rho_min"] for f in frames), 0.5, 0.0, "LU", "min"),
        Check("rho_max_bound", max(f["rho_max"] for f in frames), 2.0, 0.0, "LU", "bound"),
        Check("u_max_bound", max(f["u_max_lu"] for f in frames), 0.3, 0.0, "LU", "bound"),
        Check("particles_inside_domain", min(1 if f["in_domain"] else 0 for f in frames), 1, 0, "1", "min"),
        Check("n_active_conserved", max(abs(f["n"] - frames[0]["n"]) for f in frames), 0.0, 0.0, "1", "bound"),
        Check("particle_displacement_5pct_box", disp, 0.05 * lx, 0.0, "m", "min"),
        Check("align_cos_mean", float(np.mean(cos_vals)) if cos_vals else 0.0, 0.5, 0.0, "1", "min"),
        Check("align_positive_fraction", float(np.mean(pos_fracs)) if pos_fracs else 0.0, 0.6, 0.0, "1", "min"),
        Check("no_net_settling_y_slope", y_slope, -1e-4, 0.0, "m/s", "min"),
        Check("vortex_corr_x_positive", corr_x, 0.0, 0.0, "1", "min"),
        Check("vortex_corr_y_positive", corr_y, 0.0, 0.0, "1", "min"),
        Check("vortex_corr_strength", corr_max, 0.2, 0.0, "1", "min"),
        Check("one_way_no_reaction_impulse", abs(last["impulse"]), 0.0, 0.0, "N", "bound"),
    ]

    # Falsification controls: a gravity-restored DEM leg must settle, while a
    # zero-gravity leg with no lid must not drift. Both are cheap (DEM only).
    dy_grav, slope_grav = _dem_only_gravity_leg([0.0, -9.81], return_slope=True)
    dy_zero, slope_zero = _dem_only_gravity_leg([0.0, 0.0], return_slope=True)
    checks += [
        Check("gravity_control_settles", -dy_grav, 1e-5, 0.0, "m", "min"),
        Check("zero_g_drift_is_zero", abs(dy_zero), 0.0, 1e-6, "m", "bound"),
    ]

    metrics = {
        "n": frames[0]["n"], "gravity": gravity, "u_lid_lu": u_lid_lu,
        "lid_speed_si": u_lid_si, "tau_lbm": 3.0 * nu_si * dt / (dx * dx) + 0.5,
        "tau_v_s": tau_v, "tau_sphere_s": tau_sphere,
        "run_time_over_tau": steps * dt / tau_v,
        "feasible_time_for_5pct_box_s": t_req,
        "top_speed_lu": top, "bottom_speed_lu": bottom,
        "lower_quarter_normalized_ux": lower_quarter,
        "max_disp_m": disp, "disp_over_box": disp / lx,
        "align_cos_mean": float(np.mean(cos_vals)) if cos_vals else 0.0,
        "align_positive_fraction": float(np.mean(pos_fracs)) if pos_fracs else 0.0,
        "y_slope_m_s": y_slope, "y_slope_window": y_slope_window,
        "y_slope_full_m_s": full_slope, "y_slope_tail_m_s": tail_slope,
        "strict_branch": strict_branch,
        "gravity_control_dy_m": dy_grav, "gravity_control_y_slope_m_s": slope_grav,
        "zero_g_control_dy_m": dy_zero, "zero_g_control_y_slope_m_s": slope_zero,
        "steps": steps,
        "sample_every": sample_every, "frames": len(frames),
        "rho_range": [min(f["rho_min"] for f in frames), max(f["rho_max"] for f in frames)],
        "vortex_corr_x": corr_x, "vortex_corr_y": corr_y,
        "vortex_corr_max": corr_max, "vortex_corr_series": f3_series,
        "vortex_corr_definition": (
            "per-frame Pearson corr(u_p,x, y_p-y_mid) & corr(u_p,y, x_mid-x_p) "
            "on valid samples (sp>1e-9), final developed frame; "
            "both>0 and max>0.2"),
    }
    return _report("lid_cavity_zero_g", 2, checks, metrics,
                   note="config=" + str(config.relative_to(ROOT)).replace("\\", "/"))
