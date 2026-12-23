"""Simple Baseline Performance Measurement

A minimal test to establish baseline metrics before optimizations.
"""
import sys
import os
import time
import taichi as ti

sys.path.insert(0, "D:/YZS/lbm/src")


def measure_cpu_gpu_overhead():
    """Measure CPU vs GPU overhead for field operations."""
    print("\n" + "="*80)
    print("BASELINE PERFORMANCE TEST - Field Operations Overhead")
    print("="*80)
    
    # Create test fields
    nx, ny = 128, 256
    
    results = {}
    
    for arch_name, ti_arch in [
        ("CPU", ti.cpu),
        ("GPU (CUDA)", ti.cuda) if hasattr(ti, 'cuda') else None
    ]:
        if not ti_arch:
            continue
            
        print(f"\nTesting {arch_name}...")
        
        try:
            ti.init(
                arch=ti_arch,
                default_fp=ti.f32,
                show_info=False
            )
            
            # Allocate fields
            rho = ti.field(ti.f32, shape=(nx, ny))
            v = ti.Vector.field(2, ti.f32, shape=(nx, ny))
            
            # Kernel: simple operation
            @ti.kernel
            def step(rho: ti.template(), v: ti.template()):
                for i, j in rho:
                    rho[i, j] = rho[i, j] * 0.99 + 0.01
                    v[i, j][0] = v[i, j][0] * 0.99
            
            # Warmup
            rho.fill(1.0)
            v.fill(0.0)
            step(rho, v)
            ti.sync()
            
            # Benchmark
            n_steps = 100
            start = time.perf_counter()
            
            rho.fill(1.0)
            for _ in range(n_steps):
                step(rho, v)
            
            ti.sync()
            elapsed = time.perf_counter() - start
            
            # Count syncs (approximate from log)
            mlups = nx * ny * n_steps / elapsed / 1e6
            
            results[arch_name] = {
                'steps_per_sec': n_steps / elapsed,
                'ms_per_step': elapsed * 1000 / n_steps,
                'mlups': mlups,
                'n_steps': n_steps
            }
            
            print(f"  Steps/sec:     {results[arch_name]['steps_per_sec']:.1f}")
            print(f"  ms/step:       {results[arch_name]['ms_per_step']:.3f}")
            print(f"  MLUPS:         {mlups:.2f}")
            
            ti.reset()
            
        except Exception as e:
            print(f"  ERROR on {arch_name}: {e}")
            ti.reset()
    
    # Summary
    if len(results) >= 2:
        cpu_time = results["CPU"]['ms_per_step']
        gpu_time = results["GPU (CUDA)"]['ms_per_step']
        speedup = cpu_time / gpu_time
        
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        print(f"CPU time/step:   {cpu_time:.3f} ms")
        print(f"GPU time/step:   {gpu_time:.3f} ms")
        print(f"Speedup:         {speedup:.2f}x")
        print("="*80)
    
    return results


def measure_to_numpy_overhead(lb):
    """Measure overhead of to_numpy() calls."""
    import numpy as np
    
    print("\n" + "="*80)
    print("FIELD COPY OVERHEAD MEASUREMENT")
    print("="*80)
    
    # Fields to test
    test_fields = []
    
    # Add typical fields
    field_pairs = [
        ("rho", lb.rho),
        ("TF.S", lb.TF.S),
        ("TS.S", lb.TS.S),
        ("v", lb.v),
        ("sp_0_S", lb.species[0].S if hasattr(lb, 'species') and len(lb.species) > 0 else None)
    ]
    
    for name, field in field_pairs:
        if field is None:
            continue
            
        try:
            # Warmup
            arr = field.to_numpy()
            del arr
            
            # Measure
            n_copy = 50
            start = time.perf_counter()
            
            for _ in range(n_copy):
                arr = field.to_numpy()
                del arr
            
            elapsed = time.perf_counter() - start
            avg_ms = elapsed * 1000 / n_copy
            
            # Estimate field size
            total_elems = field.shape.num_elements if hasattr(field.shape, 'num_elements') else len(field.shape)
            total_bytes = total_elems * 4  # f32
            
            print(f"{name:20s}: {avg_ms:8.3f} ms/copy | {total_bytes/1e6:7.2f} MB | {total_bytes/avg_ms/1e6:7.1f} MB/s")
            
            ti.sync()
            
        except Exception as e:
            print(f"{name:20s}: ERROR - {e}")
    
    print("="*80)


if __name__ == "__main__":
    print("\nLoading thick_particle_ax_dt5e4.yaml...")
    
    from ruamel.yaml import YAML
    from LBM.run.runner import SimulationRunner
    
    yaml = YAML()
    with open("configs/thick_particle_ax_dt5e4.yaml", encoding="utf8") as f:
        cfg = yaml.load(f)
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("baseline")
    
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    
    # Warmup run
    for _ in range(5):
        lb.step()
    
    ti.sync()
    
    # Run measurements
    results = measure_cpu_gpu_overhead()
    
    print("\n")
    measure_to_numpy_overhead(lb)
    
    ti.reset()
    
    print("\nBaseline complete!")
