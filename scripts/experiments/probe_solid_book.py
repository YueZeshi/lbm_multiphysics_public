"""probe_solid_book.py - static per-cell solid conduction/radiation book, one format per process."""
import argparse, logging, os, sys
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import taichi as ti
from ruamel.yaml import YAML

SLOTS = 12

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--arch", default="cpu")
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = args.arch
    from LBM.run.runner import SimulationRunner
    logger = logging.getLogger("probe_solid")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    is_ax = "LBM_ax" in type(lb).__module__
    out = ti.field(ti.f64, shape=SLOTS)
    if is_ax:
        @ti.kernel
        def probe(lb: ti.template(), out: ti.template()):
            for i, j in ti.ndrange(lb.nr, lb.nz):
                if lb.solid[i, j] > 0.0 and lb.rhos[i, j] > lb.tol:
                    r = (i + 0.5) * lb.dx
                    vol = 2.0 * 3.141592653589793 * r * lb.dx * lb.dx
                    ts = lb.TS.get_physical_value(lb.TS.S[i, j])
                    tss = lb.TS.S[i, j]
                    d = lb.TS.thermal_diffusivity(i, j) if hasattr(lb.TS, "thermal_diffusivity") else 0.0
                    k = lb.TS.conductivity(i, j) if hasattr(lb.TS, "conductivity") else 0.0
                    ti.atomic_add(out[0], vol)
                    ti.atomic_add(out[1], k * vol)
                    ti.atomic_add(out[2], d * vol)
                    ti.atomic_add(out[3], lb.solid[i, j] * vol)
                    ti.atomic_add(out[4], lb.TS.radiation(i, j) * vol)
                    ti.atomic_add(out[5], 1.0)
                    ti.atomic_add(out[6], lb.TS.S[i, j])
                    ti.atomic_add(out[7], ts * vol)
    else:
        @ti.kernel
        def probe(lb: ti.template(), out: ti.template()):
            for i, j, k in ti.ndrange(lb.nx, lb.ny, lb.nz):
                idx = ti.Vector([i, j, k])
                if lb.solid[idx] > 0.0 and lb.rhos[idx] > lb.tol:
                    vol = lb.dx * lb.dx * lb.dx
                    ts = lb.TS.physical_value(lb.TS.S[idx])
                    ti.atomic_add(out[0], vol)
                    ti.atomic_add(out[1], lb.TS.thermal_conductivity(idx) * vol)
                    ti.atomic_add(out[2], lb.TS.thermal_diffusivity(idx) * vol)
                    ti.atomic_add(out[3], lb.solid[idx] * vol)
                    ti.atomic_add(out[4], lb.TS.radiation(idx) * vol)
                    ti.atomic_add(out[5], 1.0)
                    ti.atomic_add(out[6], lb.TS.S[idx])
                    ti.atomic_add(out[7], ts * vol)
    probe(lb, out)
    v = out.to_numpy()
    print(f"# {args.config}")
    print(f"# {type(lb).__name__} dx={lb.dx:g} grid={getattr(lb, 'shape', None)}")
    print(f"solid volume            : {v[0]:.6e} m3")
    print(f"sum k*V   [W/K]         : {v[1]:.6e}   mean k = {v[1]/v[0]:.6e}")
    print(f"sum D*V   [m5/s]        : {v[2]:.6e}   mean D = {v[2]/v[0]:.6e}")
    print(f"sum solid*V             : {v[3]:.6e}")
    print(f"sum rad*V [W]           : {v[4]:.6e}")
    print(f"cells                   : {v[5]:.0f}")
    print(f"mean TS.S (raw)         : {v[6]/v[5]:.6f}")
    print(f"volume-mean TS [K]      : {v[7]/v[0]:.4f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
