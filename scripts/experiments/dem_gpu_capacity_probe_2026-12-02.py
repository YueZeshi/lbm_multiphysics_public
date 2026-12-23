# -*- coding: utf-8 -*-
"""G6 capacity ladder for DEM under an explicit Taichi arch (2026-12-02).

Two independent numbers are reported: a stable-stepping ceiling (>=120 finite
frames) and an interactive fps ceiling (median <=33.3 / <=16.7 ms/frame). Both
are written as (last pass, first fail) brackets, never extrapolated. GPU rows
are emitted as SKIP when G0 says the host has no GPU -- no fake ms/frame.

Run (R07 env set below; serialize all long legs):
  .venv/Scripts/python.exe scripts/experiments/dem_gpu_capacity_probe_2026-12-02.py \
      --arch cpu --ndim 2 --sizes 1024,4096,16384 \
      --out tests/docs/experiments/dem_gpu_capacity_2026-12-02_cpu.json
  ... --arch cuda ... (GPU host only; needs G5 PASS)
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TI_CPU_MULTI_THREAD",
):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DT = 1e-5
RADIUS = 2.5e-4
DENSITY = 2500.0
WARMUP = 20
TIMED = 100
PASSES = 5
FPS_30_MS = 1000.0 / 30.0
FPS_60_MS = 1000.0 / 60.0
GPU_ARCHES = {"cuda", "gpu", "vulkan"}


def git_short():
    out = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        check=False,
    )
    return out.stdout.strip() or "unknown"


def nvidia_probe():
    import shutil
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=15,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip().splitlines()[0]
    except Exception:
        return None
    return None


def thermal_snapshot():
    """(verdict_str, gpu_temp_c, cpu_temp_c) per R92; unknown sensors => WARN."""
    try:
        from src.LBM.run.thermal_guard import read_reading, thermal_verdict
        reading = read_reading()
        code, reasons, _ = thermal_verdict(reading)
        label = {0: "PASS", 1: "WARN", 2: "BLOCK"}.get(code, "WARN")
        return label + "(" + "; ".join(reasons[:2]) + ")", \
            reading.gpu_temp_c, reading.cpu_temp_c
    except Exception as exc:  # noqa: BLE001
        return f"WARN(temperature_unknown: {exc!r})", None, None


def build_system(n, ndim, layout, arch):
    from DEM import DEMSystem
    spacing_factor = 4.0 if layout == "sparse" else 1.0
    spacing = spacing_factor * 2.0 * RADIUS
    side = int(math.ceil(n ** (1.0 / ndim)))
    domain = side * spacing + 2.0 * RADIUS
    system = DEMSystem(ndim=ndim, max_particles=n, dt=DT, seed=0, arch=arch)
    system.set_material(restitution=0.5, friction=0.3, normal_stiffness=1e4)
    g = np.zeros(ndim)
    g[-1] = -9.81
    system.set_gravity(g)
    system.set_domain(np.zeros(ndim), np.full(ndim, domain))
    system.set_wall_bc("project")
    grids = np.meshgrid(*[np.arange(side)] * ndim, indexing="ij")
    pos = np.column_stack([(grid.ravel() + 0.5) * spacing for grid in grids])[:n]
    pos = pos + RADIUS
    system.add_particles(
        pos=pos, vel=np.zeros_like(pos),
        radius=np.full(n, RADIUS), density=np.full(n, DENSITY),
    )
    return system, spacing_factor


def run_row(n, ndim, layout, arch):
    system, spacing_factor = build_system(n, ndim, layout, arch)
    system.step(WARMUP)
    passes = []
    for _ in range(PASSES):
        t0 = time.perf_counter()
        system.step(TIMED)
        t1 = time.perf_counter()
        passes.append((t1 - t0) * 1000.0 / TIMED)
    pos = system.pos.to_numpy()
    vel = system.vel.to_numpy()
    finite = bool(np.isfinite(pos).all() and np.isfinite(vel).all())
    verdict, gpu_t, cpu_t = thermal_snapshot()
    return {
        "n": n,
        "active_particles": n,
        "capacity": n,
        "ndim": ndim,
        "layout": layout,
        "spacing_over_diameter": spacing_factor,
        "substeps": system._substeps(),
        "ms_per_frame": {"passes": passes, "median": statistics.median(passes)},
        "finite": finite,
        "nan": not finite,
        "vram_mb": None,
        "gpu_temp_c": gpu_t,
        "cpu_temp_c": cpu_t,
        "thermal_verdict": verdict,
        "status": "PASS" if finite else "FAIL",
        "stop_reason": "" if finite else "NaN/non-finite",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("cpu", "cuda", "gpu", "vulkan"),
                    required=True)
    ap.add_argument("--ndim", choices=(2, 3), type=int, default=2)
    ap.add_argument("--sizes", default="1024,4096,16384",
                    help="comma-separated particle counts")
    ap.add_argument("--out", required=True, help="JSON output path")
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    gpu = nvidia_probe()
    arch = args.arch
    resolved = None
    if arch.lower() in GPU_ARCHES:
        # G0/G5: never fabricate GPU numbers on a machine without a GPU.
        if gpu is None:
            rows = [{
                "n": n, "ndim": args.ndim, "layout": layout,
                "active_particles": n, "capacity": n, "substeps": None,
                "ms_per_frame": None, "finite": None, "nan": None,
                "vram_mb": None, "gpu_temp_c": None, "cpu_temp_c": None,
                "thermal_verdict": None, "status": "SKIP",
                "state": "unavailable",
                "reason": "GPU unavailable on this machine",
                "stop_reason": "GPU unavailable on this machine",
            } for n in sizes for layout in ("sparse", "contacting")]
            payload = {
                "commit": git_short(),
                "date": "2026-12-02",
                "machine": "current workspace host, Windows, Taichi 1.7.4",
                "nvidia_smi": gpu,
                "ti_arch_requested": arch,
                "ti_arch_resolved": None,
                "gpu_available": False,
                "reason": "nvidia-smi not present; GPU ladder SKIP",
                "rows": rows,
            }
            Path(args.out).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8", newline="\n")
            print(f"GPU ladder SKIP (no GPU); wrote {args.out}")
            return 0
        ti.init(arch={"cuda": ti.cuda, "gpu": ti.gpu,
                      "vulkan": ti.vulkan}[arch])
        resolved = str(ti.cfg.arch)
        if "x64" in resolved.lower() or "cpu" in resolved.lower():
            print(f"requested={arch} resolved={resolved}; refusing GPU ladder")
            return 2
    else:
        ti.init(arch=ti.cpu, default_fp=ti.f64, cpu_max_num_threads=1)
        resolved = str(ti.cfg.arch)

    rows = []
    for layout in ("sparse", "contacting"):
        for n in sizes:
            try:
                row = run_row(n, args.ndim, layout, arch)
            except Exception as exc:  # noqa: BLE001
                row = {
                    "n": n, "ndim": args.ndim, "layout": layout,
                    "active_particles": n, "capacity": n,
                    "status": "FAIL", "stop_reason": f"{type(exc).__name__}: {exc}",
                }
            rows.append(row)
            ms = row.get("ms_per_frame")
            print(f"{layout:11s} N={n:7d}  "
                  f"{(ms['median'] if isinstance(ms, dict) else 'n/a')}  "
                  f"{row['status']}")
            if row["status"] != "PASS" or (
                isinstance(ms, dict) and ms["median"] > 1000.0
            ):
                break
    payload = {
        "commit": git_short(),
        "date": "2026-12-02",
        "machine": "current workspace host, Windows, Python 3.12.12, Taichi 1.7.4",
        "nvidia_smi": gpu,
        "ti_arch_requested": arch,
        "ti_arch_resolved": resolved,
        "gpu_available": gpu is not None and bool(
            resolved and "cuda" in resolved.lower()),
        "gpu_fps_30_ms": FPS_30_MS,
        "gpu_fps_60_ms": FPS_60_MS,
        "note": "CPU ladder is a control, NOT a GPU ceiling; "
                "GPU ceiling requires G5 PASS on a GPU host",
        "rows": rows,
    }
    Path(args.out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
