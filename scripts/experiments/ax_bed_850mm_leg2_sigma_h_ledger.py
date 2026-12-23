"""Ledger: where does Sum(H) != r*S enter the first ax scalar step?

Role:
    Diagnostic for the leg-2 ax thermal divergence.  The B4b rescale at
    `src/LBM/LBM_ax/_step_sources.py:1063-1067` is documented in-tree as a
    silent state-to-macro reconciliation that "CREATES or DESTROYS solid
    energy with no account" and that should be a no-op in a healthy run
    ("an ASSERTION is the right end state", `:1048-1062`).  At the leg-2
    operating point it is NOT a no-op: the E4 instrument measured
    `scale_g_max = 4.93` on the fluid arm at step 1 (131 cells).

    This script localises the mismatch by calling the SAME entry points that
    `LBM_ax._evolution._step_ab` calls, in the SAME order, and reading
    `Sum(H)` vs `r*S` between them.  No kernel is edited and no statement
    order inside any kernel is changed (R34); only existing entry points are
    invoked and existing fields are read host-side.

Callers:
    scripts/experiments/ax_bed_850mm_leg2_sigma_h_ledger.py --config <yaml>

Stage order replicated from `src/LBM/LBM_ax/_evolution.py:531-658` for a
config with ibm/chemistry/pyrojection all off:

    _seed_scalars_from_S -> _seed_flow -> flow.ab_step_fluid
    -> _prepare_scalar_substeps -> scalar.reset_and_step_ab_scalar_sources
    -> step_radial_substeps -> flow.ab_macro_from_G
    -> scalar.step_ab_macro_scalar -> scalar.apply_scalar_BC
    -> swap_flow_and_scalar_G -> scalar.sync_scalar_g_at_boundary
"""

import argparse
import json
import os
import sys
from pathlib import Path

for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TI_CPU_MULTI_THREAD",
):
    os.environ.setdefault(_v, "0" if _v == "TI_CPU_MULTI_THREAD" else "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

NQ = 5
# D2Q5 axisymmetric weights, recovered from the IC seed and verified to sum to 1.
W5 = (1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0)
# The IC scalar: 300 K under Trange [280, 1300] -> (300-280)/1020.
S_IC = 0.019607843831181526
# (label, i, j) -- i is the radial row (0 = axis, 65 = wall), j the axial column.
PROBES = (
    ("axis_in_slab", 0, 1868),
    ("fluid_upstream", 33, 1000),
    ("solid_slab", 33, 1868),
    ("fluid_downstream", 33, 3000),
    ("wall_in_slab", 65, 1868),
    ("inlet_interior", 33, 0),
)


def _load_solver(config_path, logger):
    """The exact `_run_production` order (runner.py:388-419)."""
    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    yaml = YAML()
    with open(config_path, "r", encoding="utf-8-sig") as fh:
        cfg = yaml.load(fh)
    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()
    return lb


def _sum5(comp):
    return sum(comp[q] for q in range(NQ))


class Ledger:
    """Host-side reader.  Every read is a `to_numpy()` of an existing field."""

    def __init__(self, lb):
        self.lb = lb
        # `r_field` is 1-D, one cell-centred radius per radial row (R29).
        self.r = lb.r_field.to_numpy().astype(np.float64)
        self.r2d = self.r[:, None]
        self.solid = lb.solid.to_numpy().astype(np.float64)
        self.stages = []

    def snapshot(self, label):
        lb = self.lb
        tf = [lb.TF_g_comp[q].to_numpy().astype(np.float64) for q in range(NQ)]
        ts = [lb.TS_g_comp[q].to_numpy().astype(np.float64) for q in range(NQ)]
        # The STREAMED buffers.  `_ab_scalar_stream` pushes into `*_G_comp`
        # (`_stream_H_TF` at _step_sources.py:1594-1599) and
        # `step_ab_macro_scalar` then copies `*_G_comp -> *_g_comp`
        # (:90).  Reading only `*_g_comp` cannot tell "the collision
        # never emitted slot q" from "the streaming never delivered it".
        tfg = [lb.TF_G_comp[q].to_numpy().astype(np.float64) for q in range(NQ)]
        tsg = [lb.TS_G_comp[q].to_numpy().astype(np.float64) for q in range(NQ)]
        tf_s = lb.TF_S.to_numpy().astype(np.float64)
        ts_s = lb.TS_S.to_numpy().astype(np.float64)

        rec = {"stage": label, "fields": {}}
        for name, comp, comp_g, macro in (("TF", tf, tfg, tf_s),
                                          ("TS", ts, tsg, ts_s)):
            h = _sum5(comp)
            ref = self.r2d * macro
            nz = np.abs(ref) > 1.0e-30
            ratio = np.full(ref.shape, np.nan)
            ratio[nz] = h[nz] / ref[nz]
            dev = np.abs(ratio - 1.0)
            dev = np.where(np.isnan(dev), 0.0, dev)
            worst = int(np.argmax(dev))
            wi, wj = np.unravel_index(worst, dev.shape)
            rec["fields"][name] = {
                "sum_h_min": float(h.min()),
                "sum_h_max": float(h.max()),
                "macro_min": float(macro.min()),
                "macro_max": float(macro.max()),
                "ratio_min": float(np.nanmin(ratio)) if nz.any() else 1.0,
                "ratio_max": float(np.nanmax(ratio)) if nz.any() else 1.0,
                "n_bind_1e-3": int((dev > 1.0e-3).sum()),
                "n_bind_1e-1": int((dev > 1.0e-1).sum()),
                "worst_i": int(wi),
                "worst_j": int(wj),
                "worst_ratio": float(ratio[wi, wj]),
                "worst_sum_h": float(h[wi, wj]),
                "worst_ref": float(ref[wi, wj]),
                "probes": {},
            }
            for plabel, i, j in PROBES:
                ref_ij = float(ref[i, j])
                rec["fields"][name]["probes"][plabel] = {
                    "sum_h": float(h[i, j]),
                    "macro": float(macro[i, j]),
                    "r": float(self.r[i]),
                    "ref": ref_ij,
                    "ratio": (float(h[i, j] / ref_ij)
                              if abs(ref_ij) > 1.0e-30 else float("nan")),
                    "solid": float(self.solid[i, j]),
                    "slots": [float(comp[q][i, j]) for q in range(NQ)],
                    "slots_g": [float(comp_g[q][i, j]) for q in range(NQ)],
                }
        self.stages.append(rec)
        return rec


def _print(rec, logger):
    logger.info("")
    logger.info("=== %s ===", rec["stage"])
    for name in ("TF", "TS"):
        f = rec["fields"][name]
        logger.info(
            "  %s sum_h[%+.4e,%+.4e] macro[%+.6e,%+.6e] ratio[%+.6f,%+.6f] "
            "bind(>1e-3)=%d bind(>1e-1)=%d",
            name, f["sum_h_min"], f["sum_h_max"], f["macro_min"],
            f["macro_max"], f["ratio_min"], f["ratio_max"],
            f["n_bind_1e-3"], f["n_bind_1e-1"],
        )
        logger.info(
            "     worst (i=%d, j=%d) ratio=%+.6e sum_h=%+.6e ref=%+.6e",
            f["worst_i"], f["worst_j"], f["worst_ratio"],
            f["worst_sum_h"], f["worst_ref"],
        )
    for plabel, i, j in PROBES:
        tfp = rec["fields"]["TF"]["probes"][plabel]
        tsp = rec["fields"]["TS"]["probes"][plabel]
        logger.info(
            "     %-18s (i=%2d,j=%4d) TF sum_h=%+.6e ref=%+.6e ratio=%+.6f | "
            "TS sum_h=%+.6e ref=%+.6e ratio=%+.6f | solid=%.3f",
            plabel, i, j, tfp["sum_h"], tfp["ref"], tfp["ratio"],
            tsp["sum_h"], tsp["ref"], tsp["ratio"], tfp["solid"],
        )


def _slot_shares(lb, i, j, r, macro):
    """Recover w5 from the seeded distribution: w5[q] = G[q] / (r*S)."""
    denom = r * macro
    if abs(denom) < 1.0e-30:
        return None
    out = {}
    for name, attr in (("TF", "TF_g_comp"), ("TS", "TS_g_comp")):
        comp = getattr(lb, attr)
        out[name] = [float(comp[q].to_numpy()[i, j]) / denom for q in range(NQ)]
    return out


def main():
    import logging

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ax_bed_850mm_thermal.yaml")
    ap.add_argument("--out", default="_tmp/wstmp/leg2_ledger/ledger.json")
    ap.add_argument("--steps", type=int, default=1)
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(message)s", stream=sys.stdout,
    )
    logger = logging.getLogger("ledger")

    lb = _load_solver(args.config, logger)
    logger.info(
        "grid nr=%d nz=%d dt=%.6e dx=%.6e solid_cells=%d",
        lb.nr, lb.nz, float(lb.dt), float(lb.dx),
        int((lb.solid.to_numpy() > 0).sum()),
    )
    led = Ledger(lb)

    rec0 = led.snapshot("S0_after_init_simulation")
    _print(rec0, logger)

    # w5 recovered from the IC seed, per field, at an interior fluid cell.
    shares = _slot_shares(lb, 33, 1000, float(lb.r_field.to_numpy()[33]),
                          float(lb.TF_S.to_numpy()[33, 1000]))
    if shares:
        for name, vals in shares.items():
            logger.info("  IC slot shares %s = %s (sum=%.6f)",
                        name, ["%+.6f" % v for v in vals], float(sum(vals)))

    # --- replicate `_step_ab` (tLattice == 0 branch) exactly ---------------
    lb._seed_scalars_from_S()
    _sync()
    _print(led.snapshot("S1_after_seed_scalars_from_S"), logger)

    lb._seed_flow()
    _sync()
    _print(led.snapshot("S2_after_seed_flow"), logger)

    lb.flow.ab_step_fluid()
    _sync()
    _print(led.snapshot("S3_after_ab_step_fluid"), logger)

    lb._prepare_scalar_substeps()
    lb.scalar.reset_and_step_ab_scalar_sources()
    _sync()
    _print(led.snapshot("S4_after_scalar_sources"), logger)

    lb.step_radial_substeps()
    _sync()
    _print(led.snapshot("S5_after_radial_substeps"), logger)

    lb.flow.ab_macro_from_G()
    _sync()
    _print(led.snapshot("S6_after_ab_macro_from_G"), logger)

    lb.scalar.step_ab_macro_scalar()
    _sync()
    _print(led.snapshot("S7_after_step_ab_macro_scalar"), logger)

    lb.scalar.apply_scalar_BC()
    _sync()
    _print(led.snapshot("S8_after_apply_scalar_BC"), logger)

    lb.swap_flow_and_scalar_G()
    _sync()
    _print(led.snapshot("S9_after_swap"), logger)

    lb.scalar.sync_scalar_g_at_boundary()
    _sync()
    _print(led.snapshot("S10_after_sync_boundary"), logger)

    # Per-slot decomposition at the two most informative cells, using the
    # shares recovered at IC: a slot that departs from w5[q] is the carrier.
    logger.info("")
    logger.info("=== per-slot H[q] / (r*w5[q]*S_ic) at probe cells ===")
    logger.info("    (w5 = [1/3, 1/6, 1/6, 1/6, 1/6] recovered from the IC seed;"
                " S_ic = 0.019607843831181526 = 300 K)")
    for plabel, i, j in (("fluid_upstream", 33, 1000),
                         ("solid_slab", 33, 1868),
                         ("inlet_interior", 33, 0),
                         ("wall_in_slab", 65, 1868)):
        r_ij = float(lb.r_field.to_numpy()[i])
        for st in led.stages:
            for name in ("TF", "TS"):
                slots = st["fields"][name]["probes"][plabel]["slots"]
                ratios = [v / (r_ij * W5[q] * S_IC)
                          for q, v in enumerate(slots)]
                logger.info(
                    "  %-16s %-30s %s slot_ratio=%s sum=%+.6e",
                    plabel, st["stage"], name,
                    ["%+.4f" % v for v in ratios], float(sum(slots)),
                )
                slots_g = st["fields"][name]["probes"][plabel]["slots_g"]
                ratios_g = [v / (r_ij * W5[q] * S_IC)
                            for q, v in enumerate(slots_g)]
                logger.info(
                    "  %-16s %-30s %s Gslot_ratio=%s Gsum=%+.6e",
                    plabel, st["stage"], name,
                    ["%+.4f" % v for v in ratios_g], float(sum(slots_g)),
                )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"config": args.config, "stages": led.stages}, fh, indent=1)
    logger.info("")
    logger.info("wrote %s", out)
    return 0


def _sync():
    import taichi as ti

    ti.sync()


if __name__ == "__main__":
    raise SystemExit(main())
