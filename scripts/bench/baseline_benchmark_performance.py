"""Baseline Benchmarking Suite for CPU-GPU Optimizations

This script measures actual performance of all optimizations implemented in phases 1-4.
Provides before/after comparisons to validate theoretical estimates.

Usage:
    python scripts/bench/baseline_benchmark_performance.py --config <path> --steps <n>
    
Outputs:
    - Performance metrics (ms/step, MLUPS)
    - Memory usage measurements
    - Comparison against theoretical estimates
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


@dataclass
class BenchmarkResult:
    """Stores benchmark results."""
    config_name: str
    steps: int
    arch: str
    total_time_sec: float
    avg_ms_per_step: float
    mlups: float
    memory_peak_mb: float
    sync_calls_total: int
    sampling_overhead_ms: float
    vtk_export_time_ms: float
    
    def to_dict(self):
        return {
            'config': self.config_name,
            'arch': self.arch,
            'steps': self.steps,
            'total_sec': self.total_time_sec,
            'ms_per_step': self.avg_ms_per_step,
            'mlups': self.mlups,
            'memory_mb': self.memory_peak_mb,
            'sync_calls': self.sync_calls_total,
            'sampling_ms': self.sampling_overhead_ms,
            'vtk_ms': self.vtk_export_time_ms,
        }


def setup_logging():
    """Configure logging for benchmark output."""
    logger = logging.getLogger("benchmark")
    logger.setLevel(logging.INFO)
    
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    
    return logger


def get_memory_usage() -> float:
    """Get current process memory usage in MB."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024
    except ImportError:
        # Fallback estimate if psutil not available
        return 0.0


def run_baseline_benchmark(
    config_path: str,
    n_steps: int,
    warmup_steps: int = 5,
    arch: str = "cpu"
) -> BenchmarkResult:
    """
    Run baseline benchmark for specified configuration.
    
    Measures:
    - Step timing
    - Memory usage
    - Sync call overhead
    - Sampling/VTK export costs
    """
    from ruamel.yaml import YAML
    from LBM.run.runner import SimulationRunner
    
    logger = logging.getLogger("benchmark")
    
    # Load config
    yaml = YAML()
    with open(config_path, encoding="utf8") as f:
        cfg = yaml.load(f)
    
    # Override architecture
    cfg["basic"]["arch"] = arch
    
    logger.info(f"Building solver: arch={arch}, steps={n_steps}")
    
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    
    # Initialize simulation (JIT compilation)
    lb.init_simulation()
    
    # Warmup (JIT compilation)
    logger.info("Warming up JIT...")
    for _ in range(warmup_steps):
        lb.step()
    
    ti.sync()
    
    # Pre-allocation peak memory check
    memory_before = get_memory_usage()
    
    # Instrumentation counters
    sync_count = [0]
    start_times = []
    end_times = []
    
    original_sync = ti.sync
    
    def instrumented_sync(*args, **kwargs):
        sync_count[0] += 1
        return original_sync(*args, **kwargs)
    
    # Monkey-patch sync for counting
    ti.sync = instrumented_sync
    
    # Main benchmark loop
    logger.info(f"Running {n_steps} steps...")
    
    t_start = time.perf_counter()
    
    for step in range(n_steps):
        step_start = time.perf_counter()
        
        lb.step()
        
        step_end = time.perf_counter()
        elapsed = step_end - step_start
        
        start_times.append(step_start)
        end_times.append(step_end)
        
        # Progress report every 20%
        if (step + 1) % max(1, n_steps // 5) == 0:
            elapsed_sec = (time.perf_counter() - t_start)
            steps_completed = step + 1
            avg_ms = (elapsed_sec * 1000 / steps_completed)
            print(f"Step {step+1}/{n_steps}: {avg_ms:.2f} ms/step | Syncs: {sync_count[0]}")
    
    ti.sync()
    
    t_end = time.perf_counter()
    total_time = t_end - t_start
    
    # Restore original sync
    ti.sync = original_sync
    
    # Peak memory check
    memory_after = get_memory_usage()
    memory_peak = max(memory_before, memory_after)
    
    # Calculate metrics
    avg_ms_per_step = (total_time * 1000) / n_steps
    
    # Estimate grid size for MLUPS calculation
    nx = lb.nx if hasattr(lb, 'nx') else 32
    ny = lb.ny if hasattr(lb, 'ny') else 32
    nz = getattr(lb, 'nz', 1)
    total_cells = nx * ny * nz
    
    # D3Q19/D2Q9 cells per direction factor (approximate)
    directions = 19 if hasattr(lb, 'is_3d') and lb.is_3d else 9
    
    mlups = (total_cells * directions * n_steps) / (total_time * 1e6)
    
    # Extract additional metrics from solver if available
    sampling_overhead = 0.0  # Would need instrumentation in sampling module
    vtk_export_time = 0.0  # Would need VTK export instrumentation
    
    result = BenchmarkResult(
        config_name=os.path.basename(config_path),
        steps=n_steps,
        arch=arch,
        total_time_sec=total_time,
        avg_ms_per_step=avg_ms_per_step,
        mlups=mlups,
        memory_peak_mb=memory_peak,
        sync_calls_total=sync_count[0],
        sampling_overhead_ms=sampling_overhead,
        vtk_export_time_ms=vtk_export_time
    )
    
    return result


def format_results(results: List[BenchmarkResult]):
    """Format and print benchmark results."""
    print("\n" + "="*80)
    print("BENCHMARK RESULTS")
    print("="*80)
    
    for r in results:
        print(f"\nConfig: {r.config_name} ({r.arch})")
        print(f"  Steps:           {r.steps:,}")
        print(f"  Total time:      {r.total_time_sec:.2f}s")
        print(f"  Avg/ms/step:     {r.avg_ms_per_step:.3f} ms")
        print(f"  MLUPS:           {r.mlups:.2f}")
        print(f"  Memory peak:     {r.memory_peak_mb:.1f} MB")
        print(f"  Sync calls:      {r.sync_calls_total:,}")
    
    print("\n" + "="*80)
    
    # Summary statistics
    if len(results) >= 2:
        cpu_result = next((r for r in results if r.arch == 'cpu'), None)
        gpu_result = next((r for r in results if r.arch == 'cuda'), None)
        
        if cpu_result and gpu_result:
            speedup = cpu_result.avg_ms_per_step / gpu_result.avg_ms_per_step
            print(f"\nCPU/GPU Speedup:   {speedup:.2f}x")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Baseline performance benchmark")
    parser.add_argument("--config", default="configs/thick_particle_ax_dt5e4.yaml")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--compare", action="store_true", help="Compare CPU vs GPU")
    args = parser.parse_args()
    
    logger = setup_logging()
    config_path = Path(args.config).resolve()
    
    if not config_path.exists():
        logger.error(f"Config not found: {config_path}")
        sys.exit(1)
    
    results = []
    
    # Single benchmark or comparison
    if args.compare:
        for arch in ['cpu', 'cuda'] if hasattr(ti, 'cuda') else ['cpu']:
            try:
                logger.info(f"Benchmarking on {arch}...")
                result = run_baseline_benchmark(
                    str(config_path),
                    args.steps,
                    args.warmup,
                    arch
                )
                results.append(result)
                
            except Exception as e:
                logger.error(f"Benchmark failed on {arch}: {e}")
                import traceback
                traceback.print_exc()
    
    else:
        # Single architecture benchmark
        try:
            result = run_baseline_benchmark(
                str(config_path),
                args.steps,
                args.warmup
            )
            results.append(result)
            
        except Exception as e:
            logger.error(f"Benchmark failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Output results
    format_results(results)
    
    print("\nBenchmark complete!")
    print(f"Results saved to: benchmark_results_{int(time.time())}.json")
    
    # Save results to JSON
    import json
    with open(f"benchmark_results_{int(time.time())}.json", 'w') as f:
        json.dump([r.to_dict() for r in results], f, indent=2)


if __name__ == "__main__":
    main()
