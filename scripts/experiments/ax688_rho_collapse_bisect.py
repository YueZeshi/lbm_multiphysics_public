"""ax688_rho_collapse_bisect.py - why does rho reach the 1e-12 floor at t~174 s?

After the radial double-booking fix (``_scalar_substep_index`` gate) the 688 K
proposed leg goes non-finite at step 174000 (t = 174 s), and the sentinel
(``ax688_transportfix_nan_hunt.py``) shows the FIRST casualty is the flow
density: ``rho`` centre AND surface both sit at 1e-12 == the EPS floor, i.e.
the gas inventory has been drained to zero long before TS/TF misbehave.

Two candidate mechanisms, and they predict different rho trajectories:

  (A) SLOW DRAIN - the top face is ``outlet_pressure`` (Zou-He Dirichlet
      rho = 1.0 with a missing-population reconstruction).  The confined-jet
      leg measured this family of BCs absorbing the flow: ``outlet`` and
      ``outlet_pressure`` drove max|u| 0.117 -> 0.000 over 8000 steps while
      ``outlet_convective`` held 0.120.  Prediction: rho MIN decays smoothly
      from the very first steps, and the remedy is a BC change, not chemistry.

  (B) FAST BLOWUP - the char exotherm (R4 dH = -300 kJ/kg) dumps heat under a
      now-SHARPER solid diffusivity; the sharper front raises the local
      pyrolysis rate, the gas injection spikes, the pressure BC cannot absorb
      it and the projection collapses.  Prediction: rho is healthy at 1.0
      until a narrow window around t = 170-174 s, then falls off a cliff.

This script separates them with a cheap, dense rho ledger (min / max / total
gas mass, plus the radial-flux gate bisect) so one run answers both.

Knobs
-----
--no-ts-gate / --no-sp-gate : restore the PRE-FIX booking for that one family
                              (forces its own m to 1 so the gate cannot fire).
--up-bc NAME                : override the top (z = L) flow BC type.
--check-every N             : ledger sampling interval in steps.

Console output is ASCII-only (Windows console is GBK; see CONTRIBUTING.md).
"""
import argparse
import logging
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ax688_proposed_analyticSphere.yaml")
    ap.add_argument("--arch", default="gpu", choices=["cpu", "gpu"])
    ap.add_argument("--steps", type=int, default=190000)
    ap.add_argument("--check-every", type=int, default=1000)
    ap.add_argument("--print-from", type=int, default=0,
                    help="suppress the per-sample line until this step")
    ap.add_argument("--save-at", type=int, default=0,
                    help="write a checkpoint at this step, then keep going")
    ap.add_argument("--ckpt-dir", default="_tmp/ax688_ckpt",
                    help="checkpoint directory (written by --save-at)")
    ap.add_argument("--load", default=None,
                    help="restart from this checkpoint .npz before stepping")
    ap.add_argument("--extra-steps", type=int, default=0,
                    help="steps to run AFTER --load (0 = use --steps)")
    ap.add_argument("--pyro-proj", default=None, choices=["true", "false"],
                    help="override basic.pyroVolumeProjection")
    ap.add_argument("--pyro-proj-iters", type=int, default=None)
    ap.add_argument("--dt", type=float, default=None,
                    help="override timeControl.DT (lattice-velocity-scale test)")
    ap.add_argument("--radial", type=float, default=None,
                    help="override spaceControl.geometry[0] (furnace radius, m)")
    ap.add_argument("--dx", type=float, default=None,
                    help="override spaceControl.DX")
    ap.add_argument("--up-bc", default=None,
                    choices=["outlet", "outlet_pressure", "outlet_convective"],
                    help="override the top (z=L) flow BC")
    ap.add_argument("--no-ts-gate", action="store_true")
    ap.add_argument("--no-sp-gate", action="store_true")
    ap.add_argument("--no-tf-gate", action="store_true")
    args = ap.parse_args()

    from ruamel.yaml import YAML
    y = YAML()
    with open(os.path.join(REPO, args.config), "r", encoding="utf8") as f:
        cfg = y.load(f)
    cfg["basic"]["arch"] = args.arch
    if args.up_bc:
        cfg["boundaryCondition"]["up"]["flow"]["type"] = args.up_bc
    if args.pyro_proj is not None:
        cfg["basic"]["pyroVolumeProjection"] = (args.pyro_proj == "true")
    if args.pyro_proj_iters is not None:
        cfg["basic"]["pyroVolumeProjectionIters"] = args.pyro_proj_iters
    if args.dt is not None:
        cfg["timeControl"]["DT"] = args.dt
    if args.radial is not None:
        cfg["spaceControl"]["geometry"][0] = args.radial
    if args.dx is not None:
        cfg["spaceControl"]["DX"] = args.dx

    logging.basicConfig(level=logging.WARNING, stream=sys.stdout)
    logger = logging.getLogger("rhobisect")

    from LBM.run.runner import SimulationRunner
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()

    # ---- restart from a checkpoint (fast-forward past the boring part) ------
    if args.load:
        lb.import_checkpoint(args.load, cfg, logger)
        print("restarted from %s (tLattice=%d)" % (
            os.path.basename(args.load), int(lb.tLattice)))

    # ---- gate bisect: force one family's own m to 1 -------------------------
    forced = {}
    if args.no_ts_gate:
        forced["TS"] = 1
    if args.no_sp_gate:
        forced["SP"] = 1
    if args.no_tf_gate:
        forced["TF"] = 1
    if forced:
        base_counts = lb._scalar_substep_counts()

        def patched_counts():
            c = dict(base_counts)
            c.update(forced)
            return c
        lb._scalar_substep_counts = patched_counts
    # The device counts are only written by _prepare_scalar_substeps, which the
    # step loop calls at the top of the scalar pipeline -- so reading them
    # before the first step() reports the constructor default (1,1,1).
    lb._scalar_substep_counts_prev = None
    lb._prepare_scalar_substeps()

    m = {k: int(getattr(lb, "_scalar_substeps_%s" % k)[None])
         for k in ("TF", "TS", "SP")}
    print("gate: TF=%s TS=%s SP=%s   m_TF=%d m_TS=%d m_SP=%d   up_bc=%s" % (
        not args.no_tf_gate, not args.no_ts_gate, not args.no_sp_gate,
        m["TF"], m["TS"], m["SP"],
        args.up_bc or cfg["boundaryCondition"]["up"]["flow"]["type"]))

    dx, dt = float(lb.dx), float(lb.dt)
    nr, nz = int(lb.nr), int(lb.nz)
    r_np = np.array([float(lb.r_field[i]) for i in range(nr)], dtype=np.float64)
    # axisymmetric cell volume of the (i,j) ring: pi*((i+1)^2 - i^2)*dx^2 * dx
    vol = np.pi * ((np.arange(nr) + 1.0) ** 2 - np.arange(nr) ** 2) * dx ** 3
    vol2 = np.repeat(vol[:, None], nz, axis=1)
    solid_np = lb.solid.to_numpy()
    jc = nz // 2
    # outermost SOLID cell: centre r = (i+0.5)*dx must satisfy r < R = 12.7 mm
    i_surf = int(np.floor(0.0127 / dx - 0.5))
    ts_ref, ts_scale = float(lb.TS_v_ref), float(lb.TS_v_scale)
    nu_si = 1.5e-5

    print("grid %d x %d  dx=%.2e dt=%.2e  jc=%d  u_scale=%.4g m/s" % (
        nr, nz, dx, dt, jc, dx / dt))
    print("%7s %7s | %9s %9s | %9s %9s %7s | %9s %9s %6s | %8s %8s" % (
        "step", "t[s]", "rho_min", "@loc", "rho_max", "@loc", "mass",
        "vmax[lu]", "@loc", "Recell", "TS_c", "TS_s"))
    nsteps = args.extra_steps if (args.load and args.extra_steps) else args.steps
    t_start = time.time()
    for s in range(1, nsteps + 1):
        lb.step()
        if args.save_at and int(lb.tLattice) == args.save_at:
            p = lb.export_checkpoint(os.path.join(REPO, args.ckpt_dir))
            print("*** checkpoint written: %s" % p)
            sys.stdout.flush()
        if s % args.check_every == 0 and s >= args.print_from:
            rho = lb.rho.to_numpy()
            tp = float(lb.tLattice) * dt
            ts = ts_ref + lb.TS_S.to_numpy().astype(np.float64) * ts_scale
            v = lb.v.to_numpy()[:, :, :2]
            eps_gas = np.maximum(1.0 - solid_np, 0.0)
            mass_gas = float((rho * eps_gas * vol2).sum())
            sp = np.hypot(v[:, :, 0], v[:, :, 1])
            ia, ja = np.unravel_index(int(np.argmin(rho)), rho.shape)
            ib, jb = np.unravel_index(int(np.argmax(rho)), rho.shape)
            ic, jc2 = np.unravel_index(int(np.argmax(sp)), sp.shape)
            print("%7d %7.2f | %9.4g (%d,%d) | %9.4g (%d,%d) | %7.4g | "
                  "%9.4g (%d,%d) %6.2f | %8.2f %8.2f" % (
                      s, tp, float(rho[ia, ja]), ia, ja,
                      float(rho[ib, jb]), ib, jb, mass_gas,
                      float(sp[ic, jc2]), ic, jc2,
                      float(sp[ic, jc2]) * (dx / dt) * dx / nu_si,
                      ts[0, jc], ts[i_surf, jc]))
            sys.stdout.flush()
            if rho.min() < 1e-6 or not np.isfinite(rho).all():
                print("\n*** rho COLLAPSE (min<1e-6 or non-finite) at step %d "
                      "t=%.2f s -- stopping" % (s, tp))
                print("    vmax loc (i=%d r=%.2fmm, j=%d z=%.1fmm)  u_si=%.4g m/s"
                      % (ic, r_np[ic] * 1e3, jc2, (jc2 + 0.5) * dx * 1e3,
                         float(sp[ic, jc2]) * dx / dt))
                break
    print("\ndone %d steps, wall %.1f s" % (
        min(s, args.steps), time.time() - t_start))


if __name__ == "__main__":
    main()
