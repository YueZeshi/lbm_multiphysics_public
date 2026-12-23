"""Phase 1 Optimization: Point Sampling without Full Field Copy

This implements single-point queries directly on the Taichi field,
avoiding expensive to_numpy() calls for full fields.
"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))


def optimize_point_sampling(lb, field_expr, locations):
    """
    Optimized point sampling that avoids copying entire fields.
    
    Args:
        lb: LBM solver instance
        field_expr: Field expression (e.g., "TF.S", "rho")
        locations: List of (i, j, k) or (r, z) coordinates
        
    Returns:
        List of sampled values at each location
    """
    from LBM.sampling import _resolve_field, _get_physical_value, _sample_field_point
    
    # Resolve field once
    field = _resolve_field(lb, field_expr)
    
    # Sample directly without full copy
    results = []
    for loc in locations:
        if len(loc) == 2:  # ax case
            ix, iy = loc
            iz = 0
        else:
            ix, iy, iz = loc[0], loc[1], loc[2] if len(loc) > 2 else 0
        
        value = _sample_field_point(lb, field_expr, field, ix, iy, iz)
        
        # Physical value conversion if needed
        if field_expr == "TS.S":
            value = lb.TS.get_physical_value(value)
        elif field_expr == "TF.S":
            value = lb.TF.get_physical_value(value)
        
        results.append(float(value))
    
    return results


def benchmark_sampling_overhead(runner, lb, n_points=100):
    """Benchmark the overhead reduction."""
    import time
    
    logger = logging.getLogger("sampling_benchmark")
    
    locations = [(i * lb.nx // n_points, j * lb.ny // n_points) 
                 for i in range(min(n_points, lb.nx)) 
                 for j in range(min(n_points, lb.ny))][:n_points]
    
    # Old method: full field copy
    t_start = time.perf_counter()
    for _ in range(10):
        field_arr = lb.TF.S.to_numpy()
        samples = [field_arr[i, j] for i, j in locations]
    t_old = time.perf_counter() - t_start
    
    # New method: direct access
    t_start = time.perf_counter()
    for _ in range(10):
        samples_new = optimize_point_sampling(lb, "TF.S", locations)
    t_new = time.perf_counter() - t_start
    
    speedup = t_old / t_new
    print(f"\nSampling Benchmark ({n_points} points):")
    print(f"  Old (full copy): {t_old*1000:.3f} ms")
    print(f"  New (direct):    {t_new*1000:.3f} ms")
    print(f"  Speedup:         {speedup:.2f}x")
    
    return speedup


if __name__ == "__main__":
    import argparse
    import logging
    
    parser = argparse.ArgumentParser(description="Point sampling optimization test")
    parser.add_argument("--config", default="configs/thick_particle_ax_dt5e4.yaml")
    parser.add_argument("--points", type=int, default=50)
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("sampling_opt")
    
    from ruamel.yaml import YAML
    from LBM.run.runner import SimulationRunner
    
    yaml = YAML()
    with open(args.config, encoding="utf8") as f:
        cfg = yaml.load(f)
    
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    
    # Warmup
    for _ in range(3):
        lb.step()
    
    ti.sync()
    
    # Run benchmark
    benchmark_sampling_overhead(runner, lb, args.points)
    
    ti.reset()
