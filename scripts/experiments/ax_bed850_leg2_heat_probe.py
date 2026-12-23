"""ax_bed850_leg2_heat_probe.py -- leg 2 thermal gate, mesh-coarsened for cost.

Drives configs/ax_bed850_leg2_heat_probe.yaml.  The full 850 mm leg-2 case costs
3.95e6 steps for ONE radial diffusion time (t_diff = R^2/alpha_s = 1038 s at the
leg-1 lattice), so the thermal machinery is gated here on a coarser mesh that
keeps the same radial geometry, the same properties and the same nu_LU.  The
front depth x_f = sqrt(alpha*t) is a material result, so it is mesh-independent
and the check is still meaningful.

Criteria (all pre-registered before the run):
  A  t = 0: TS == 300 K everywhere (nothing is pre-heated)
  B  radial ordering: TS(r=R) > TS(mid) > TS(axis) at every open station
  C  front speed: the radius where TS has risen by > 1 K sits within ~2x of
     x_f = sqrt(alpha_s * t) measured inward from the wall
  D  axial flatness in the open section: TS at fixed r varies little with z
  E  the inlet gas stays at 300 K
  F  finiteness of TS / TF / rho / v

ASCII output only (Windows console is GBK; see CONTRIBUTING.md).
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

K_S = 0.20487
RHO_S = 630.0
CP_S = 1500.0
ALPHA_S = K_S / (RHO_S * CP_S)
R_TUBE = 0.015
T_DIFF = R_TUBE ** 2 / ALPHA_S

Z_OPEN_UP = (0.005, 0.040)      # open transport upstream of the stack
Z_QZ_UP = (0.045, 0.060)
Z_BIO = (0.060, 0.065)
Z_QZ_DN = (0.065, 0.080)


def load(cfg_path, arch, logger):
    from ruamel.yaml import YAML
    from LBM.run.runner import SimulationRunner
    with open(os.path.join(REPO, cfg_path), "r", encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = arch
    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()
    return lb, runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ax_bed850_leg2_heat_probe.yaml")
    ap.add_argument("--arch", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--steps", type=int, default=157700)
    ap.add_argument("--out", default="runs/ax_bed850_leg2probe")
    ap.add_argument("--diag-every", type=int, default=20000)
    ap.add_argument("--dump-every", type=int, default=50000)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("leg2p")
    os.makedirs(os.path.join(REPO, args.out), exist_ok=True)

    t0 = time.time()
    lb, runner = load(args.config, args.arch, logger)
    dx, dt = float(lb.dx), float(lb.dt)
    nr, nz = lb.nr, lb.nz
    r = np.array([float(lb.r_field[i]) for i in range(nr)])
    z = np.arange(nz) * dx
    ts_ref, ts_scale = float(lb.TS_v_ref), float(lb.TS_v_scale)
    tf_ref, tf_scale = float(lb.TF_v_ref), float(lb.TF_v_scale)
    logger.info("[leg2p] grid %dx%d  DX=%.4e  DT=%.4e  steps=%d (%.1f s)",
                nr, nz, dx, dt, args.steps, args.steps * dt)
    logger.info("[leg2p] alpha_s=%.4e  t_diff(R)=%.1f s", ALPHA_S, T_DIFF)

    # A: nothing pre-heated
    S0 = lb.TS_S.to_numpy().astype(np.float64)
    T0 = ts_ref + S0 * ts_scale
    t0_spread = float(T0.max() - T0.min())
    logger.info("[leg2p] A cold start: TS spread = %.3e K (expect 0)", t0_spread)

    # The wall ramp now sits on the SOLID face (thermalSolid), not the gas
    # face: a TF ramp only stamps the gas wall row, and the gas has no radial
    # path into the bed interior at these diffusivities.  Accept whichever
    # family the loader recorded -- the shape is the same tuple.
    ramp_T = None
    for entry in (getattr(runner, "ramps", []) or []):
        if entry[0] in ("TF", "TS"):
            ramp_T = entry

    def wall_T(t):
        if ramp_T is None:
            return 300.0
        _, _, start, rate, end = ramp_T
        return min(start + rate * t, end)

    for step in range(1, args.steps + 1):
        # THE RAMP MUST BE APPLIED EVERY STEP.  The loader records it on the
        # RUNNER (runner.ramps), not on the solver, and _run_production() is
        # what normally calls _apply_ramps() once per step.  Driving lb.step()
        # directly -- as this script does -- skips it, and the wall then stays
        # at its initial 300 K forever while the gas and bed never heat up.
        # Measured: without this line TF_S stayed exactly 0 (== 300 K) for all
        # 157,700 steps; with it the wall tracks 15 K/min as declared.
        runner._apply_ramps(lb)
        lb.step()
        if step % args.diag_every == 0 or step == args.steps:
            T = ts_ref + lb.TS_S.to_numpy().astype(np.float64) * ts_scale
            F = tf_ref + lb.TF_S.to_numpy().astype(np.float64) * tf_scale
            rho = lb.rho.to_numpy()
            v = lb.v.to_numpy()
            if not (np.all(np.isfinite(T)) and np.all(np.isfinite(F))
                    and np.all(np.isfinite(rho)) and np.all(np.isfinite(v))):
                logger.error("[leg2p] ABORT: non-finite field at step %d", step)
                return 2
            t = step * dt
            logger.info("[leg2p] step %7d t=%7.1fs wall=%.1fK  "
                        "TS[r=R]=%7.2f TS[axis]=%7.2f TF[in]=%.2f TSmax=%.2f wall=%.0fs",
                        step, t, wall_T(t), float(T[-1, :].max()),
                        float(T[0, :].max()), float(F[0, 0]), float(T.max()),
                        time.time() - t0)
        if step % args.dump_every == 0:
            np.savez(os.path.join(REPO, args.out, "fields_%07d.npz" % step),
                     TS_S=lb.TS_S.to_numpy(), TF_S=lb.TF_S.to_numpy(),
                     rho=lb.rho.to_numpy(), v=lb.v.to_numpy(),
                     solid=lb.solid.to_numpy(), r_field=r, z=z, dx=dx, dt=dt)

    # ---------------- final readout ----------------
    T = ts_ref + lb.TS_S.to_numpy().astype(np.float64) * ts_scale
    F = tf_ref + lb.TF_S.to_numpy().astype(np.float64) * tf_scale
    rho = lb.rho.to_numpy()
    v = lb.v.to_numpy()
    t_final = args.steps * dt
    x_front = float(np.sqrt(ALPHA_S * t_final))

    # B: radial ordering in the open upstream section
    stations_mm = [10.0, 20.0, 30.0]
    radial = {}
    for zmm in stations_mm:
        j = int(round(zmm / 1000.0 / dx))
        col = T[:, j]
        radial[zmm] = dict(wall=float(col[-1]), mid=float(col[nr // 2]),
                           axis=float(col[0]), span=float(col.max() - col.min()),
                           monotone=bool(np.all(np.diff(col) <= 1e-9)))

    # C: where has the temperature actually risen > 1 K from the wall side?
    j_probe = int(round(0.020 / dx))             # z = 20 mm, open section
    col = T[:, j_probe]
    risen = np.where(col - col[0] > 1.0)[0]      # indices with >1 K above axis
    front_idx = int(risen[0]) if risen.size else nr
    x_meas = (nr - 1 - front_idx) * dx           # depth inward from the wall

    # D: axial flatness at fixed r in the open section
    j0, j1 = int(0.005 / dx), int(0.040 / dx)
    ax_spread = float(T[:, j0:j1].max() - T[:, j0:j1].min())

    summary = {
        "grid": "%dx%d" % (nr, nz), "steps": args.steps, "dx": dx, "dt": dt,
        "t_final_s": t_final, "wall_T_final": wall_T(t_final),
        "alpha_s": ALPHA_S, "t_diff_R_s": T_DIFF,
        "A_t0_spread_K": t0_spread,
        "x_front_analytic_mm": x_front * 1e3,
        "x_front_measured_mm": x_meas * 1e3,
        "x_front_ratio_meas_over_analytic": x_meas / x_front if x_front else None,
        "front_idx_from_wall": nr - 1 - front_idx,
        "TS_min": float(T.min()), "TS_max": float(T.max()),
        "TS_wall_max": float(T[-1, :].max()),
        "TS_axis_max": float(T[0, :].max()),
        "TF_inlet": float(F[0, 0]),
        "axial_spread_open_K": ax_spread,
        "radial_stations": {str(k): vv for k, vv in radial.items()},
        "rho_min": float(rho.min()), "rho_max": float(rho.max()),
        "finite": bool(np.all(np.isfinite(T)) and np.all(np.isfinite(F))
                       and np.all(np.isfinite(rho)) and np.all(np.isfinite(v))),
        "wall_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(REPO, args.out, "summary.json"), "w",
              encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(REPO, args.out, "fields_final.npz"),
             TS_S=lb.TS_S.to_numpy(), TF_S=lb.TF_S.to_numpy(),
             rho=rho, v=v, solid=lb.solid.to_numpy(), r_field=r, z=z, dx=dx, dt=dt)

    print("=" * 74)
    print("LEG 2 PROBE (flow + porous + temperature + radiation) -- RESULT")
    print("=" * 74)
    print("  run %.1f s, wall ramp reached %.1f K" % (t_final, summary["wall_T_final"]))
    print("  alpha_s = %.4e m2/s   t_diff(R) = %.0f s" % (ALPHA_S, T_DIFF))
    print("  A cold start        : TS spread at t=0 = %.3e K" % t0_spread)
    print("-" * 74)
    for zmm in stations_mm:
        d = radial[zmm]
        print("  B z=%4.0f mm  TS wall=%7.2f K  mid=%7.2f  axis=%7.2f  span=%6.2f K  monotone=%s"
              % (zmm, d["wall"], d["mid"], d["axis"], d["span"], d["monotone"]))
    print("-" * 74)
    print("  C front depth       : analytic sqrt(alpha t) = %.2f mm, measured = %.2f mm, ratio = %.2f"
          % (x_front * 1e3, x_meas * 1e3,
             x_meas / x_front if x_front else float("nan")))
    print("  D axial spread (open) = %.3f K" % ax_spread)
    print("  E inlet gas TF       = %.2f K (expect 300.00)" % float(F[0, 0]))
    print("  TS global range     = [%.2f, %.2f] K" % (summary["TS_min"], summary["TS_max"]))
    print("  rho range           = [%.5f, %.5f]" % (summary["rho_min"], summary["rho_max"]))
    print("  F finiteness        = %s" % ("PASS" if summary["finite"] else "FAIL"))
    print("  wall clock          = %.0f s" % summary["wall_seconds"])
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
