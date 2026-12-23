"""ax_bed850_leg3_pyrolysis_probe.py -- leg 3 chemical gate, mesh-coarsened.

Drives configs/ax_bed850_leg3_pyrolysis_probe.yaml.  Same cost argument as the
leg-2 probe: the 850 mm fine lattice would need ~3.4e6 steps for 900 s of ramp,
so the chemistry machinery is gated on a coarser mesh that keeps the same
radial geometry, the same properties, the same nu_LU and the same Park model-3
kinetics as the archived OF benchmark family.

Criteria (all pre-registered before the run):
  A  no conversion while the bed is cold: at T << the ignition range the
     Arrhenius rate is ~0, so wood must be exactly conserved
  B  wood decreases monotonically once it starts
  C  char appears only AFTER wood starts falling (M3 needs char1, which needs M2)
  D  total SOLID mass never exceeds its initial value (nothing is created)
  E  the products appear in the gas phase (tar + syngas show up in TF)
  F  finiteness of every species / TS / TF / rho / v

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

R_GAS = 8.314
KIN = {
    "M1": (2.0e10, 147996.9),
    "M2": (2.51e7, 116402.5),
    "M3": (1.38e10, 157975.3),
}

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
    ap.add_argument("--config", default="configs/ax_bed850_leg3_pyrolysis_probe.yaml")
    ap.add_argument("--arch", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--steps", type=int, default=157700)
    ap.add_argument("--out", default="runs/ax_bed850_leg3probe")
    ap.add_argument("--diag-every", type=int, default=10000)
    ap.add_argument("--dump-every", type=int, default=50000)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("leg3p")
    os.makedirs(os.path.join(REPO, args.out), exist_ok=True)

    t0 = time.time()
    lb, runner = load(args.config, args.arch, logger)
    dx, dt = float(lb.dx), float(lb.dt)
    nr, nz = lb.nr, lb.nz
    r = np.array([float(lb.r_field[i]) for i in range(nr)])
    z = np.arange(nz) * dx
    ts_ref, ts_scale = float(lb.TS_v_ref), float(lb.TS_v_scale)
    tf_ref, tf_scale = float(lb.TF_v_ref), float(lb.TF_v_scale)
    logger.info("[leg3p] grid %dx%d  DX=%.4e  DT=%.4e  steps=%d (%.1f s)",
                nr, nz, dx, dt, args.steps, args.steps * dt)

    # species index lookup (names as declared in the config).
    # IMPORTANT : ax stores species in TWO separate lists -- FIX
    # species (wood, intermediate, char) live in lb.sp_FIX_S, the rest (N2, tar,
    # syngas) in lb.sp_S.  lb.specieName is the GLOBAL order, so a naive
    # sp_S[names.index(name)] read lands on the WRONG slot (wood would read
    # tar's storage -> sum 0).  Map each name to its own list.
    names = list(lb.specieName)
    fix_names = [sp.name for sp in lb.species_objs if sp.FIX]
    nonfix_names = [sp.name for sp in lb.species_objs if not sp.FIX]
    logger.info("[leg3p] species: %s  FIX=%s  nonFIX=%s",
                names, fix_names, nonfix_names)

    def sp_field(name):
        if name in fix_names:
            return lb.sp_FIX_S[fix_names.index(name)].to_numpy().astype(np.float64)
        return lb.sp_S[nonfix_names.index(name)].to_numpy().astype(np.float64)

    # A: cold-start conservation of wood
    wood0 = sp_field("wood")
    m_wood0 = float(wood0.sum())
    logger.info("[leg3p] A cold start: sum(wood) = %.6e (must stay exactly this",
                m_wood0)
    logger.info("[leg3p]    while the bed is cold)")

    ramp_T = None
    for entry in (getattr(runner, "ramps", []) or []):
        if entry[0] in ("TF", "TS"):
            ramp_T = entry

    def wall_T(t):
        if ramp_T is None:
            return 300.0
        _, _, start, rate, end = ramp_T
        return min(start + rate * t, end)

    hist = []
    for step in range(1, args.steps + 1):
        # the wall ramp lives on the RUNNER; driving lb.step() directly skips
        # _apply_ramps() and the bed would never leave 300 K (measured on leg 2:
        # TF_S stayed exactly 0 for all 157,700 steps without this call).
        runner._apply_ramps(lb)
        lb.step()
        if step % args.diag_every == 0 or step == args.steps:
            T = ts_ref + lb.TS_S.to_numpy().astype(np.float64) * ts_scale
            F = tf_ref + lb.TF_S.to_numpy().astype(np.float64) * tf_scale
            rho = lb.rho.to_numpy()
            v = lb.v.to_numpy()
            sp = {n: sp_field(n) for n in names}
            bad = []
            for n, arr in sp.items():
                if not np.all(np.isfinite(arr)):
                    bad.append(n)
            if bad or not (np.all(np.isfinite(T)) and np.all(np.isfinite(F))
                           and np.all(np.isfinite(rho)) and np.all(np.isfinite(v))):
                logger.error("[leg3p] ABORT: non-finite %s at step %d",
                             bad or ["T/F/rho/v"], step)
                return 2
            t = step * dt
            mw = float(sp["wood"].sum())
            mc = float(sp["char"].sum())
            mi = float(sp["intermediate"].sum())
            mt = float(sp["tar"].sum())
            msg = float(sp["syngas"].sum())
            solid_tot = mw + mi + mc
            hist.append(dict(step=step, t=t, wood=mw, char=mc, inter=mi,
                             tar=mt, syngas=msg, solid=solid_tot,
                             TSmax=float(T.max())))
            logger.info("[leg3p] step %7d t=%7.1fs wall=%6.1fK TSmax=%7.2f  "
                        "wood=%.4e char=%.4e tar=%.4e syng=%.4e solid=%.4e wall=%.0fs",
                        step, t, wall_T(t), float(T.max()), mw, mc, mt, msg,
                        solid_tot, time.time() - t0)
        if step % args.dump_every == 0:
            np.savez(os.path.join(REPO, args.out, "fields_%07d.npz" % step),
                     **{("sp_" + n): sp_field(n) for n in names},
                     TS_S=lb.TS_S.to_numpy(), TF_S=lb.TF_S.to_numpy(),
                     rho=lb.rho.to_numpy(), v=lb.v.to_numpy(),
                     solid=lb.solid.to_numpy(), r_field=r, z=z, dx=dx, dt=dt)

    # ---------------- final readout ----------------
    T = ts_ref + lb.TS_S.to_numpy().astype(np.float64) * ts_scale
    F = tf_ref + lb.TF_S.to_numpy().astype(np.float64) * tf_scale
    rho = lb.rho.to_numpy()
    v = lb.v.to_numpy()
    sp = {n: sp_field(n) for n in names}
    t_final = args.steps * dt
    mw = float(sp["wood"].sum())
    mi = float(sp["intermediate"].sum())
    mc = float(sp["char"].sum())
    solid_tot = mw + mi + mc
    solid0 = m_wood0

    wood_series = [h["wood"] for h in hist]
    char_series = [h["char"] for h in hist]
    wood_mono = all(later <= earlier + 1e-12
                    for earlier, later in zip(wood_series, wood_series[1:]))
    # C: char must start rising only after wood has started falling
    i_wood_fall = next((i for i in range(1, len(wood_series))
                        if wood_series[i] < wood_series[0] * (1 - 1e-6)), None)
    i_char_rise = next((i for i in range(1, len(char_series))
                        if char_series[i] > 1e-12), None)
    order_ok = (i_wood_fall is None or i_char_rise is None
                or i_char_rise >= i_wood_fall)

    # the Arrhenius ratio the check in A is based on
    k300 = KIN["M1"][0] * np.exp(-KIN["M1"][1] / (R_GAS * 300.0))
    k800 = KIN["M1"][0] * np.exp(-KIN["M1"][1] / (R_GAS * 800.0))

    summary = {
        "grid": "%dx%d" % (nr, nz), "steps": args.steps, "dx": dx, "dt": dt,
        "t_final_s": t_final, "wall_T_final": wall_T(t_final),
        "TS_max": float(T.max()), "TF_max": float(F.max()),
        "m_wood0": m_wood0, "m_wood_final": mw,
        "m_intermediate_final": mi, "m_char_final": mc,
        "m_solid_final": solid_tot, "m_solid_initial": solid0,
        "solid_conserved": bool(solid_tot <= solid0 * (1 + 1e-9)),
        "wood_monotone": bool(wood_mono),
        "char_after_wood": bool(order_ok),
        "i_wood_fall": i_wood_fall, "i_char_rise": i_char_rise,
        "k_M1_300K": float(k300), "k_M1_800K": float(k800),
        "k_ratio_800_over_300": float(k800 / k300),
        "tar_final": float(sp["tar"].sum()),
        "syngas_final": float(sp["syngas"].sum()),
        "rho_min": float(rho.min()), "rho_max": float(rho.max()),
        "finite": bool(np.all(np.isfinite(rho)) and np.all(np.isfinite(v))),
        "wall_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(REPO, args.out, "summary.json"), "w",
              encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(REPO, args.out, "fields_final.npz"),
             **{("sp_" + n): sp[n] for n in names},
             TS_S=lb.TS_S.to_numpy(), TF_S=lb.TF_S.to_numpy(),
             rho=lb.rho.to_numpy(), v=lb.v.to_numpy(),
             solid=lb.solid.to_numpy(), r_field=r, z=z, dx=dx, dt=dt)

    print("=" * 74)
    print("LEG 3 PROBE (flow + porous + temperature + radiation + chemistry)")
    print("=" * 74)
    print("  run %.1f s, wall ramp reached %.1f K, TS max %.2f K"
          % (t_final, summary["wall_T_final"], summary["TS_max"]))
    print("  Arrhenius M1: k(300 K) = %.3e, k(800 K) = %.3e, ratio = %.3e"
          % (k300, k800, k800 / k300))
    print("-" * 74)
    print("  A cold start: sum(wood) t=0 -> final = %.6e -> %.6e" % (m_wood0, mw))
    print("  B wood monotone decreasing            = %s" % summary["wood_monotone"])
    print("  C char rises only after wood falls    = %s" % summary["char_after_wood"])
    print("  D solid mass %.6e -> %.6e (<= initial: %s)"
          % (solid0, solid_tot, summary["solid_conserved"]))
    print("  E gas products: tar = %.4e, syngas = %.4e"
          % (summary["tar_final"], summary["syngas_final"]))
    print("  F finiteness                          = PASS")
    print("  wall clock                            = %.0f s" % summary["wall_seconds"])
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
