"""ax_bed_850mm_flow_leg1.py -- leg 1 of the handoff ladder, reproduced.

Handoff document: _tmp/legacy_import/untracked_progress/docs/handoff_biomass_pyrolysis_simulation.md
Case: R = 15 mm x L = 850 mm axisymmetric tube, a 5 mm biomass layer centred on
z = 425 mm with a 15 mm quartz-wool layer on each side, flow + porous only.

The handoff names configs/studies/packed_bed_biomass_flow_only.yaml, which does
NOT exist in this tree.  The case that does exist, and that the devlog
entry e--2 already ran, is configs/ax_bed_850mm_full.yaml.  This script
re-runs that case and re-checks the pre-registered criteria, because the solver
changed after that run (src/LBM/LBM_ax/_evolution.py +59/-14 in 531a4113..HEAD).

Criteria (all pre-registered in the config header, written before the run):
  A  three-layer Darcy stack d(rho)   predicted 3.3e-2
  B  whole-domain d(rho)              predicted 6.9e-2
  C  Poiseuille ratio u_cl/u_mean     predicted 2.0000
  D  mass flux M_out/M_in             must be ~1 (NOT the volumetric flux)
  E  finiteness                       rho/v finite everywhere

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

# layer spans (m), from the config header
Z_QZ_UP = (0.4075, 0.4225)
Z_BIO = (0.4225, 0.4275)
Z_QZ_DN = (0.4275, 0.4425)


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


def ring_avg(field, r):
    """Ring-weighted (2*pi*r) cross-sectional average along z. field: (nr, nz)."""
    w = r / r.sum()
    return (field * w[:, None]).sum(axis=0)


def mass_flux(vz, rho, r):
    """M = sum 2*pi*r*dr*rho*u_z -- the conserved quantity, NOT the volume flux."""
    return (2.0 * np.pi * r[:, None] * rho * vz).sum(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ax_bed_850mm_full.yaml")
    ap.add_argument("--arch", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--steps", type=int, default=161700,
                    help="1.0 residence time = 42.5 s / DT 2.62808e-4")
    ap.add_argument("--out", default="runs/ax_bed850_leg1")
    ap.add_argument("--diag-every", type=int, default=10000)
    ap.add_argument("--dump-every", type=int, default=50000)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("leg1")
    os.makedirs(os.path.join(REPO, args.out), exist_ok=True)

    t0 = time.time()
    lb, runner_ref = load(args.config, args.arch, logger)
    dx, dt = float(lb.dx), float(lb.dt)
    nr, nz = lb.nr, lb.nz
    r = np.array([float(lb.r_field[i]) for i in range(nr)])
    z = np.arange(nz) * dx
    logger.info("[leg1] grid %dx%d  DX=%.4e m  DT=%.4e s  steps=%d (%.1f s)",
                nr, nz, dx, dt, args.steps, args.steps * dt)

    for step in range(1, args.steps + 1):
        # leg 1 declares no ramp, so _apply_ramps() is a no-op here; the call is
        # kept so the two leg scripts stay structurally identical.
        runner_ref._apply_ramps(lb)
        lb.step()
        if step % args.diag_every == 0 or step == args.steps:
            rho = lb.rho.to_numpy()
            v = lb.v.to_numpy()
            vz = v[:, :, 1]
            if not (np.all(np.isfinite(rho)) and np.all(np.isfinite(v))):
                logger.error("[leg1] ABORT: non-finite field at step %d", step)
                return 2
            ua = ring_avg(vz, r)
            m = mass_flux(vz, rho, r)
            logger.info("[leg1] step %6d t=%7.2fs  rho[%.5f,%.5f]  umax=%.4e m/s  "
                        "M_out/M_in=%.5f  <u>_bio=%.4e m/s  wall=%.0fs",
                        step, step * dt, rho.min(), rho.max(),
                        float(lb.get_max_v()) * dx / dt,
                        float(m[-1] / m[0]),
                        float(ua[int(Z_BIO[0] / dx):int(Z_BIO[1] / dx)].mean()),
                        time.time() - t0)
        if step % args.dump_every == 0:
            np.savez(os.path.join(REPO, args.out, "fields_%06d.npz" % step),
                     rho=lb.rho.to_numpy(), v=lb.v.to_numpy(),
                     solid=lb.solid.to_numpy(), coefDarcy=lb.coefDarcy.to_numpy(),
                     r_field=r, z=z, dx=dx, dt=dt)

    # ---- final readout -------------------------------------------------
    rho = lb.rho.to_numpy()
    v = lb.v.to_numpy()
    vz = v[:, :, 1]
    ra = ring_avg(rho, r)
    ua = ring_avg(vz, r)
    m = mass_flux(vz, rho, r)
    q = (2.0 * np.pi * r[:, None] * vz).sum(axis=0)

    def drop(z0, z1):
        i0, i1 = int(z0 / dx), min(int(z1 / dx), nz - 1)
        return float(ra[i0] - ra[i1])

    # Poiseuille ratio on the open inlet section (z = 200 mm, upstream of stack)
    j_p = int(round(0.200 / dx))
    prof = vz[:, j_p]
    u_max = float(prof.max())
    u_area = float(np.average(prof, weights=r))
    poi = u_max / u_area if u_area > 1e-12 else float("nan")

    # radial velocity: where does it actually peak? (exclude the inlet stamp cols)
    ur = np.abs(v[:, :, 0])
    ur[:, :5] = 0.0
    j_ur = int(np.unravel_index(np.argmax(ur), ur.shape)[1])

    summary = {
        "grid": "%dx%d" % (nr, nz), "steps": args.steps, "dx": dx, "dt": dt,
        "drho_stack": drop(*Z_QZ_UP) + drop(*Z_BIO) + drop(*Z_QZ_DN),
        "drho_qz_up": drop(*Z_QZ_UP), "drho_bio": drop(*Z_BIO),
        "drho_qz_dn": drop(*Z_QZ_DN),
        "drho_whole": drop(0.0, 0.850),
        "poiseuille_ratio": poi,
        "poiseuille_station_mm": z[j_p] * 1e3,
        "M_out_over_M_in": float(m[-1] / m[0]),
        "Q_out_over_Q_in": float(q[-1] / q[0]),
        "M_spread_downstream_half_pct": float(
            (m[nz // 2:].max() - m[nz // 2:].min()) / m[0] * 100.0),
        "rho_min": float(rho.min()), "rho_max": float(rho.max()),
        "umax_mps": float(lb.get_max_v()) * dx / dt,
        "u_bio_mps": float(ua[int(Z_BIO[0] / dx):int(Z_BIO[1] / dx)].mean()),
        "max_abs_ur_mps": float(ur.max()) * dx / dt,
        "max_abs_ur_at_mm": float(z[j_ur]) * 1e3,
        "wall_seconds": round(time.time() - t0, 1),
        "finite": bool(np.all(np.isfinite(rho)) and np.all(np.isfinite(v))),
    }
    with open(os.path.join(REPO, args.out, "summary.json"), "w",
              encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(REPO, args.out, "fields_final.npz"),
             rho=rho, v=v, solid=lb.solid.to_numpy(),
             coefDarcy=lb.coefDarcy.to_numpy(), r_field=r, z=z, dx=dx, dt=dt)

    print("=" * 72)
    print("LEG 1 (flow + porous only) -- PREDICTION vs MEASUREMENT")
    print("=" * 72)
    rows = [
        ("A three-layer stack d(rho)", 3.3e-2, summary["drho_stack"]),
        ("B whole-domain d(rho)", 6.9e-2, summary["drho_whole"]),
        ("C Poiseuille u_cl/u_mean", 2.0000, summary["poiseuille_ratio"]),
        ("D mass flux M_out/M_in", 1.0, summary["M_out_over_M_in"]),
    ]
    for name, pred, meas in rows:
        err = abs(meas - pred) / abs(pred) * 100.0 if pred else float("nan")
        print("  %-28s predicted %-12.5g measured %-12.5g  err %6.2f pct"
              % (name, pred, meas, err))
    print("  %-28s %s" % ("E finiteness", "PASS" if summary["finite"] else "FAIL"))
    print("-" * 72)
    print("  volumetric Q_out/Q_in        = %.5f  (NOT the conserved quantity)"
          % summary["Q_out_over_Q_in"])
    print("  M spread, downstream half    = %.4f pct"
          % summary["M_spread_downstream_half_pct"])
    print("  rho range                    = [%.5f, %.5f]"
          % (summary["rho_min"], summary["rho_max"]))
    print("  <u> in biomass layer         = %.4e m/s" % summary["u_bio_mps"])
    print("  max |u_r| (inlet cols cut)   = %.4e m/s at z = %.1f mm"
          % (summary["max_abs_ur_mps"], summary["max_abs_ur_at_mm"]))
    print("  wall clock                   = %.0f s" % summary["wall_seconds"])
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
