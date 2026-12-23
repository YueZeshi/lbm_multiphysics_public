"""LBM 步速现场探针（2D / 3D / ax）— 只测量，不改求解器（GPU 优化基线）。

Role:
    在真实机器上量三种格式的整步墙钟与 MLUPS，给出可解析的 arch 解析、热闸判定、
    预热与重复读数；拒绝「请求 GPU 却静默回落 CPU」。可选 `--seed-gradient` 用非零
    速度场避免测到空场，并在 JSON 里记录活性读数。本机无 GPU 时只产出 CPU 基线，
    不写任何 GPU 加速比（R59）。
Callers:
    命令行手工运行；`scripts/bench/lbm_block_dim_sweep.py`；GPU 优化分析
    `tests/docs/experiments/lbm2d_gpu_optimization_analysis_2026-12-04.md`。

用法（本仓 .venv）：
    .venv/Scripts/python.exe -X utf8 scripts/bench/lbm_step_perf_probe.py \
        --format 2d --arch cpu --nx 256 --ny 64 --streaming ab --steps 200 --warmup 50 --repeats 3
    .venv/Scripts/python.exe -X utf8 scripts/bench/lbm_step_perf_probe.py \
        --format 3d --arch cuda --nx 48 --ny 48 --nz 48 --streaming ab --seed-gradient
    .venv/Scripts/python.exe -X utf8 scripts/bench/lbm_step_perf_probe.py \
        --format ax --arch cuda --nx 48 --ny 48 --streaming ab --seed-gradient

读数写 JSON（默认 tests/docs/experiments/<format>_step_perf_<时间>.json）；stdout 只打印摘要。
"""

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
SRC = os.environ.get("LBM_PROBE_SRC") or os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import taichi as ti  # noqa: E402

from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.run.thermal_guard import read_reading, thermal_verdict  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

ARCH_CHOICES = ("cpu", "cuda", "gpu", "vulkan")
_ARCH_TO_TI = {"cpu": ti.cpu, "cuda": ti.cuda, "gpu": ti.gpu, "vulkan": ti.vulkan}
# ET 只有 2D 实现（3D/ax 无 ET kernel）；ax 为单格式 strict Guo。
STREAM_CHOICES = {
    "2d": ("ab", "aa", "et", "slbm"),
    "3d": ("ab", "aa", "slbm"),
    "ax": ("ab", "aa", "slbm"),
}


def resolve_arch(token):
    if token not in _ARCH_TO_TI:
        raise ValueError(f"--arch must be one of {ARCH_CHOICES}, got {token!r}")
    return _ARCH_TO_TI[token]


def check_runtime_arch(token):
    """请求 GPU 但 Taichi 静默回落到 x64 ⇒ 响亮拒绝（与 DEM _backend 同一 G2 纪律）。"""
    resolved = str(ti.cfg.arch).lower()
    if token == "cuda" and "cuda" not in resolved:
        ok = False
    elif token == "vulkan" and "vulkan" not in resolved:
        ok = False
    elif token == "cpu":
        ok = "x64" in resolved or "cpu" in resolved
    else:
        ok = not ("x64" in resolved or "cpu" in resolved)
    if not ok:
        raise RuntimeError(
            f"arch request {token!r} was not honoured: resolved={resolved}. "
            "GPU unavailable or silently fell back to CPU; refusing to report a "
            "GPU number. Use --arch cpu for a CPU baseline, or fix the driver."
        )
    return str(ti.cfg.arch)


def thermal_check():
    reading = read_reading(timeout=6.0)
    code, reasons, suggestions = thermal_verdict(reading)
    return {
        "summary": reading.summary(),
        "gpu_temp_c": reading.gpu_temp_c,
        "cpu_temp_c": reading.cpu_temp_c,
        "gpu_util_pct": reading.gpu_util_pct,
        "exit_code": code,
        "verdict": {0: "PASS", 1: "WARN", 2: "BLOCK"}[code],
        "reasons": reasons,
        "suggestions": suggestions,
    }


def run_case(args):
    requested_ti = resolve_arch(args.arch)
    ti.init(
        arch=requested_ti,
        default_fp=ti.f32,
        offline_cache=True,
        advanced_optimization=True,
    )
    resolved = check_runtime_arch(args.arch)

    therm = thermal_check()
    if therm["exit_code"] == 2:
        raise RuntimeError(f"thermal BLOCK: {therm['reasons']}")

    dx = 1.0e-3
    stream = STREAMING_MODEL[args.streaming.upper()]
    if args.format == "2d":
        lb = LBM2DSolver(
            X=args.nx * dx, Y=args.ny * dx, dx=dx, dt=dx, streaming_model=stream
        )
        # BC must be set before init_simulation (kernel compile-time dispatch).
        if args.bc == "nee-box":
            lb.set_BCs([BC_FLOW.periodic, BC_FLOW.periodic, BC_FLOW.wall, BC_FLOW.wall])
        elif args.bc == "nee-wall":
            lb.set_BCs([BC_FLOW.wall] * 4)
        lb.init_simulation()
        cells = args.nx * args.ny
    elif args.format == "3d":
        lb = LBM3DSolver(
            X=args.nx * dx,
            Y=args.ny * dx,
            Z=args.nz * dx,
            dx=dx,
            dt=dx,
            streaming_model=stream,
        )
        # BC must be set before init_simulation (kernel compile-time dispatch).
        # 6 faces: x-, x+, y-, y+, z-, z+.
        if args.bc == "nee-box":
            lb.set_BCs([BC_FLOW.periodic, BC_FLOW.periodic,
                        BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall])
        elif args.bc == "nee-wall":
            lb.set_BCs([BC_FLOW.wall] * 6)
        lb.init_simulation()
        cells = args.nx * args.ny * args.nz
    else:
        lb = LBM2DAxialSolver(
            Lx=args.nx * dx,
            Ly=args.ny * dx,
            nz=args.ny,
            dx=dx,
            dt=dx,
            isThermal=False,
            isChemical=False,
            isPoro=False,
            streaming_model=stream,
            collision_model=COLLISION_MODEL.BGK,
        )
        # ax 的 v 每步由 G 恢复：不设驱动 BC 就是死场（与 ax 位级门的 R70 教训一致）。
        lb.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
        lb.set_BCs(lb.bc)
        lb.set_v_BC_value(2, [0.0, 0.01, 0.0])
        lb.set_rho_BC_value(2, 1.0)
        lb.set_rho_BC_value(3, 1.0)
        lb.set_rho_unity()
        lb.init_kernel()
        cells = args.nx * args.ny

    liveness = None
    if args.seed_gradient and args.format in ("2d", "3d"):

        @ti.kernel
        def seed_velocity(v: ti.template(), nxi: ti.i32, nyi: ti.i32):
            for j in range(nyi):
                for i in range(nxi):
                    # Wall-compatible liveness seed: the tangential component
                    # vanishes at the j=0 / j=ny-1 wall rows (sin profile), and
                    # there is no wall-normal injection. A linear (j+1)/ny seed
                    # drives nonzero v_y into NEE no-slip walls and diverges to
                    # NaN over the 50+3x200 steps a repeat probe runs, which
                    # trips the R70 liveness gate on nee-box/nee-wall even with
                    # an idle GPU. Periodic arms are unaffected (same finite
                    # field, still nonzero peak_u).
                    v[i, j, 0][0] = 0.02 * ti.sin(3.14159265 * (j + 1) / (nyi + 1))
                    v[i, j, 0][1] = 0.0

        @ti.kernel
        def seed_velocity3d(v: ti.template(), ni: ti.i32):
            for k in range(ni):
                for j in range(ni):
                    for i in range(ni):
                        v[i, j, k][0] = 0.02 * (i + 1) / ni
                        v[i, j, k][1] = 0.005 * (j + 1) / ni

        if args.format == "2d":
            seed_velocity(lb.v, args.nx, args.ny)
        else:
            seed_velocity3d(lb.v, args.nx)

    # 预热两臂（R67）：JIT 编译 + 第一次 launch 不进计时。
    for _ in range(args.warmup):
        lb.step()

    cell_steps = cells * args.steps
    reps = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        for _ in range(args.steps):
            lb.step()  # step() 末尾自带 ti.sync()（默认 LBM_STEP_SYNC_INTERVAL=1）
        # With LBM_STEP_SYNC_INTERVAL > 1 (or 0) the step no longer syncs every time,
        # so the last few launches are still in flight when the loop ends. Drain them
        # inside the timer, otherwise the arm reports work it never waited for.
        # No-op when the interval is 1 (already synced by the last step).
        ti.sync()
        elapsed = time.perf_counter() - t0
        reps.append(
            {
                "elapsed_s": round(elapsed, 6),
                "ms_per_step": round(elapsed * 1.0e3 / args.steps, 4),
                "mlups": round(cell_steps / (elapsed * 1.0e6), 2),
            }
        )

    mlups = [r["mlups"] for r in reps]
    # 活性读数放在计时之后（to_numpy 自身会同步，不污染墙钟；R67）。
    vel = lb.v.to_numpy()
    rho = lb.rho.to_numpy()
    liveness = {
        "peak_u": round(
            float(max(abs(float(vel.max())), abs(float(vel.min())))), 8
        ),
        "rho_dev": round(
            float(max(abs(float(rho.max() - 1.0)), abs(float(rho.min() - 1.0)))), 8
        ),
        "finite": bool(all(bool(np.isfinite(a).all()) for a in (vel, rho))),
    }
    return {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "arch_requested": args.arch,
        "arch_resolved": resolved,
        "gpu_available": not ("x64" in resolved.lower() or "cpu" in resolved.lower()),
        "taichi_version": ti.__version__,
        "format": args.format,
        "streaming": args.streaming,
        "bc": args.bc,
        "bc_resolved": ([str(b) for b in lb.bc] if args.format == "2d" else None),
        "seed_gradient": bool(args.seed_gradient),
        "grid": {"nx": args.nx, "ny": args.ny, "nz": args.nz if args.format == "3d" else 1, "cells": cells},
        "liveness": liveness,
        "steps_per_repeat": args.steps,
        "warmup_steps": args.warmup,
        "repeats": args.repeats,
        "thermal": therm,
        "measurements": reps,
        "mlups_median": round(statistics.median(mlups), 2),
        "mlups_min": round(min(mlups), 2),
        "mlups_max": round(max(mlups), 2),
        "note": (
            "GPU run; keep hardware/temperature provenance with this JSON."
        )
        if not ("x64" in resolved.lower() or "cpu" in resolved.lower())
        else (
            "CPU baseline only; do NOT interpret as GPU performance. "
            "For GPU numbers rerun --arch cuda on a real card and keep this JSON."
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format", choices=tuple(STREAM_CHOICES), default="2d")
    p.add_argument("--arch", choices=ARCH_CHOICES, default="cpu")
    p.add_argument("--nx", type=int, default=256)
    p.add_argument("--ny", type=int, default=64)
    p.add_argument("--nz", type=int, default=64, help="3D only; ignored by 2D/ax")
    p.add_argument("--streaming", choices=STREAM_CHOICES["2d"] + STREAM_CHOICES["3d"], default="ab")
    p.add_argument("--bc", choices=("periodic", "nee-box", "nee-wall"), default="periodic",
                   help="2D/3D boundary preset. nee-* exercises the NEE BC+sync kernel path.")
    p.add_argument("--seed-gradient", action="store_true", help="seed nonzero velocity before timing")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default=None, help="JSON output path")
    a = p.parse_args()
    for key in ("nx", "ny", "steps", "warmup", "repeats"):
        if getattr(a, key) <= 0:
            p.error(f"--{key} must be positive")
    if a.format == "3d" and a.nz <= 0:
        p.error("--nz must be positive for --format 3d")
    if a.streaming not in STREAM_CHOICES[a.format]:
        p.error(f"--streaming {a.streaming!r} not available for --format {a.format}")
    if a.bc != "periodic" and a.format == "ax":
        p.error("--bc nee-box/nee-wall is not implemented for --format ax")

    report = run_case(a)
    out = a.out or os.path.join(
        REPO,
        "tests",
        "docs",
        "experiments",
        a.format + "_step_perf_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print(
        f"format={a.format} arch={report['arch_resolved']} streaming={a.streaming} "
        f"grid={a.nx}x{a.ny}" + (f"x{a.nz}" if a.format == "3d" else "") +
        f" steps={a.steps} warmup={a.warmup} "
        f"MLUPS median={report['mlups_median']} "
        f"[{report['mlups_min']}..{report['mlups_max']}] "
        f"liveness={report['liveness']} "
        f"thermal={report['thermal']['verdict']}"
    )
    print(f"evidence: {os.path.relpath(out, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
