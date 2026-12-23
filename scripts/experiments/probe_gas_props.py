"""probe_gas_props.py — print the gas thermal caliper (cp, k, alpha) at fixed T.

Role:
    One-format-at-a-time probe: build the solver named in ``--config``, then read
    ``capacity_m`` / ``conductivity`` / ``diff_coefficient`` / ``rho_phys`` /
    ``eucken_dynamic_mu`` at a single cell for each requested temperature.  This is
    how the park6 twins' gas-side caliper is compared cell-for-cell without running
    a transient (the 3D legs cost ~22 min each, ax ~100 s).

Callers:
    Manual parity work; see tests/docs/experiments/park6_3d_2026-11-01/README.md §8.4.

Usage:
    python scripts/experiments/probe_gas_props.py \
        --config configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_dyn_euck.yaml \
        --temps 305,500,879 --cell 3,3,3

    Each format is probed in its OWN process (two Taichi solvers in one process can
    hit an access violation on kernel launch — CONTRIBUTING.md R60).
"""

import argparse
import logging
import os
import sys

os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import taichi as ti  # noqa: E402
from ruamel.yaml import YAML  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--temps", default="305,500,879")
    ap.add_argument("--cell", default="3,3,3", help="i,j,k (k ignored on ax)")
    ap.add_argument("--arch", default="cpu")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = args.arch

    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("probe")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.WARNING)

    runner = SimulationRunner(cfg, logger)
    # `_load_all` reads `self.mode` for the time/output-control dispatch; the public
    # `run(mode=...)` is the only place that sets it, so a bare property probe has to
    # stamp the production mode itself.
    runner.mode = "production"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    is_ax = "LBM_ax" in type(lb).__module__ + type(lb).__name__ or hasattr(lb, "NR")
    i, j, k = (int(v) for v in args.cell.split(","))
    out = ti.field(ti.f32, shape=6)

    if is_ax:
        from LBM.LBM_ax._step_sources import fluid_capacity_model as ax_cp

        @ti.kernel
        def probe(lb: ti.template(), out: ti.template(), ii: ti.i32, jj: ti.i32):
            out[0] = ax_cp(lb, lb.TF.get_physical_value(lb.TF.S[ii, jj]))
            out[3] = lb._rho_phys(ii, jj)
            out[4] = lb.flow._eucken_dynamic_mu(ii, jj)
            out[5] = lb.rho[ii, jj]

        def run(T):
            lb.TF.S.fill((T - lb.TF.v_ref) / lb.TF.v_scale)
            probe(lb, out, i, j)
            vals = out.to_numpy()
            # ax computes kappa inside `_fluid_diffusivity`; `_eucken.py` is its host
            # mirror (same C1/C2 and Cv = cp - R), and line 513 of `_step_sources.py`
            # is alpha = kappa/(rho_phys*cp) with no pore divisor.
            from LBM.LBM_ax._eucken import eucken_conductivity as ax_k

            tr = lb.TF.Trange
            rows = lb.TF.NASA_coef
            mu = float(vals[4])
            kappa = ax_k(mu, float(T), tr, rows, float(lb._gas_R)) if mu > 0.0 else 0.0
            cp = float(vals[0])
            vals[1] = kappa
            vals[2] = kappa / max(float(vals[3]), 1e-12) / max(cp, 1e-12) * lb.dt / lb.dx**2
            return vals

    else:
        @ti.kernel
        def probe(lb: ti.template(), out: ti.template()):
            idx = ti.Vector([i, j, k])
            out[0] = lb.TF.capacity_m(idx)
            out[1] = lb.TF.conductivity(idx)
            out[2] = lb.TF.diff_coefficient(idx)
            out[3] = lb._rho_phys(idx)
            out[4] = lb.eucken_dynamic_mu(idx)
            out[5] = lb.rho[idx]

        def run(T):
            lb.TF.S.fill((T - lb.TF.v_ref) / lb.TF.v_scale)
            probe(lb, out)
            return out.to_numpy()

    print(f"# {args.config}  ({type(lb).__name__})  dx={lb.dx:g} dt={lb.dt:g}")
    print(f"# gasState: p0={getattr(lb, '_gas_p0', 0.0):g} R={getattr(lb, '_gas_R', 0.0):g}")
    print("| T [K] | cp [J/kgK] | k [W/mK] | D_lu | rho_phys | mu [Pa s] | rho_lat |")
    print("|---|---|---|---|---|---|---|")
    for T in (float(t) for t in args.temps.split(",")):
        cp, kappa, D, rho_phys, mu, rho_lat = (float(v) for v in run(T))
        print(f"| {T:.0f} | {cp:.2f} | {kappa:.5f} | {D:.6e} | {rho_phys:.4f} | "
              f"{mu:.4e} | {rho_lat:.5f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
