"""probe_exchange_book.py — sum the solid/fluid exchange book (area, capacities).

Role:
    One-format-at-a-time static probe: build the solver named in ``--config``,
    initialise it, then integrate over the cells that actually exchange heat
    (``0 < solid < 1`` and ``rhos > tol``) the three quantities the LTNE kernel
    uses: ``h_sav = exchangeCoef * exchangeSurface`` (W/m3K), the gas volumetric
    capacity ``c_f`` (J/m3K) and the solid one ``c_s`` (J/m3K).  Volume weights
    are the format's own measure (ax: ``2*pi*r*dx*dx``; 3D: ``dx**3``; 2D:
    ``dx**3`` over the single-cell z slab).

Callers:
    Manual parity work on park6.  README §8.6 shows why: the exchange channel
    delivers +64.3 K to the ax solid versus +117.5 K to the 3D one, and the
    kernel caps ``q <= dT * c_f``, so the culprit is either the per-cell area
    book or the mixed-cell population.

Usage:
    python scripts/experiments/probe_exchange_book.py --config <cfg>

    One format per process (two Taichi solvers in one process can hit an access
    violation on kernel launch — CONTRIBUTING.md R60).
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

SLOTS = 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--arch", default="cpu")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = args.arch

    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("probe_exchange")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.WARNING)

    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    is_ax = "LBM_ax" in type(lb).__module__ or hasattr(lb, "NR")
    out = ti.field(ti.f64, shape=SLOTS)

    if is_ax:
        from LBM.LBM_ax._step_sources import fluid_capacity, solid_capacity_model

        @ti.kernel
        def probe(lb: ti.template(), out: ti.template()):
            for i, j in ti.ndrange(lb.nr, lb.nz):
                if lb.solid[i, j] > 0.0 and lb.rhos[i, j] > lb.tol:
                    r = (i + 0.5) * lb.dx
                    vol = 2.0 * 3.141592653589793 * r * lb.dx * lb.dx
                    tfs = lb.TF.get_physical_value(lb.TF.S[i, j])
                    tss = lb.TS.get_physical_value(lb.TS.S[i, j])
                    ha = lb.TS_exchangeCoef[i, j] * lb.TS_exchangeSurface[i, j]
                    cf = fluid_capacity(lb, tfs, i, j)
                    cs = solid_capacity_model(lb, tss, i, j) * ti.max(lb.rhos[i, j], lb.tol)
                    ti.atomic_add(out[0], ha)
                    ti.atomic_add(out[1], ha * vol)
                    ti.atomic_add(out[2], cf * vol)
                    ti.atomic_add(out[3], cs * vol)
                    ti.atomic_add(out[4], 1.0)
                    ti.atomic_add(out[5], vol)
                    ti.atomic_add(out[6], lb.solid[i, j] * vol)
                    ti.atomic_add(out[7], lb.TS_radiation_surface[i, j] * vol)
    else:
        @ti.kernel
        def probe(lb: ti.template(), out: ti.template()):
            nx, ny, nz = lb.nx, lb.ny, lb.nz
            for i, j, k in ti.ndrange(nx, ny, nz):
                idx = ti.Vector([i, j, k])
                if lb.solid[idx] > 0.0 and lb.solid[idx] < 1.0 and lb.rhos[idx] > lb.tol:
                    vol = lb.dx * lb.dx * lb.dx
                    ha = lb.TS.exchangeCoef[idx] * lb.TS.exchangeSurface[idx]
                    cf = lb.TF.volumetric_heat_capacity(idx)
                    cs = lb.TS.volumetric_heat_capacity(idx)
                    ti.atomic_add(out[0], ha)
                    ti.atomic_add(out[1], ha * vol)
                    ti.atomic_add(out[2], cf * vol)
                    ti.atomic_add(out[3], cs * vol)
                    ti.atomic_add(out[4], 1.0)
                    ti.atomic_add(out[5], vol)
                    ti.atomic_add(out[6], lb.solid[idx] * vol)
                    ti.atomic_add(out[7], lb.TS.radiation_surface[idx] * vol)

    probe(lb, out)
    vals = out.to_numpy()
    n_mixed, vol_mixed, vol_solid, rad = vals[4], vals[5], vals[6], vals[7]
    print(f"# {args.config}")
    shape = getattr(lb, "shape", None)
    print(f"# {type(lb).__name__}  dx={lb.dx:g} dt={lb.dt:g}  grid={shape}")
    print(f"# mixed cells (0<solid<1): {n_mixed:.0f}   mixed volume: {vol_mixed:.4e} m3"
          f"   solid volume: {vol_solid:.4e} m3")
    print("| quantity | value |")
    print("|---|---|")
    print(f"| sum h*A (unweighted, 1/m) | {vals[0]:.6e} |")
    print(f"| sum h*A*V  [W/K] | {vals[1]:.4e} |")
    print(f"| sum c_f*V  [J/K] | {vals[2]:.4e} |")
    print(f"| sum c_s*V  [J/K] | {vals[3]:.4e} |")
    if vol_mixed > 0.0:
        print(f"| mean h*A per mixed cell [1/m] | {vals[0] / n_mixed:.4e} |")
        print(f"| mean h*A per mixed volume [1/m2] | {vals[1] / vol_mixed:.4e} |")
        print(f"| mean c_f [J/m3K] | {vals[2] / vol_mixed:.4e} |")
        print(f"| mean c_s [J/m3K] | {vals[3] / vol_mixed:.4e} |")
        if vals[2] > 0.0:
            print(f"| c_s / c_f | {vals[3] / vals[2]:.3f} |")
    print(f"| sum radiation_surface*V [m2] | {rad:.6e} |")
    if vol_solid > 0.0:
        print(f"| radiation area / solid volume [1/m] | {rad / vol_solid:.4e} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
