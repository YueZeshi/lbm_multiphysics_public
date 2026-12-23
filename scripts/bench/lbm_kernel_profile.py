"""LBM 逐步内核耗时剖析（GPU 现场诊断，只读计时，不改求解器算术）。

Role:
    用 Taichi 的 kernel profiler 在真实 GPU 上量一个整步内每个 kernel 的占比，
    为「优化哪一段」提供可复现的分母（2D / 3D / ax、各流送格式）。剖析器只在
    kernel 外打 CUDA event，不改 kernel 语句序列（CONTRIBUTING.md R34）；读数带
    `instrumented=true`，绝对值比无剖析的探针偏大，只用于**相对占比**。
Callers:
    命令行手工运行（GPU 优化迭代）；结果落 `tests/docs/experiments/`。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (REPO, os.path.join(REPO, "src"), os.path.join(REPO, "scripts", "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import taichi as ti  # noqa: E402

import lbm_step_perf_probe as probe  # noqa: E402
from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402


_ROW = re.compile(
    r"^\[\s*([\d.]+)%\s+([\d.]+)\s+s\s+(\d+)x\s*\|\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+ms\]\s+(\S.*)$"
)


def capture_kernel_table() -> str:
    """抓 `print_kernel_profiler_info` 的 count 表（Taichi 1.7.4 只给文本表）。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ti.profiler.print_kernel_profiler_info()
    return buf.getvalue()


def parse_kernel_table(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        m = _ROW.match(line.strip())
        if not m:
            continue
        share, _total_s, count, _min_ms, avg_ms, _max_ms, name = m.groups()
        rows.append(
            {
                "name": name.strip(),
                "count": int(count),
                "avg_ms": float(avg_ms),
                "total_time_ms": float(avg_ms) * int(count),
                "share_pct": float(share),
            }
        )
    return rows


def build(args):
    dx = 1.0e-3
    stream = STREAMING_MODEL[args.streaming.upper()]
    if args.format == "2d":
        lb = LBM2DSolver(X=args.nx * dx, Y=args.ny * dx, dx=dx, dt=dx, streaming_model=stream)
        lb.init_simulation()
        return lb, args.nx * args.ny
    if args.format == "3d":
        lb = LBM3DSolver(
            X=args.nx * dx, Y=args.ny * dx, Z=args.nz * dx, dx=dx, dt=dx, streaming_model=stream
        )
        lb.init_simulation()
        return lb, args.nx * args.ny * args.nz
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
    lb.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
    lb.set_BCs(lb.bc)
    lb.set_v_BC_value(2, [0.0, 0.01, 0.0])
    lb.set_rho_BC_value(2, 1.0)
    lb.set_rho_BC_value(3, 1.0)
    lb.set_rho_unity()
    lb.init_kernel()
    return lb, args.nx * args.ny


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format", choices=("2d", "3d", "ax"), default="2d")
    p.add_argument("--arch", default="cuda", choices=probe.ARCH_CHOICES)
    p.add_argument("--nx", type=int, default=1024)
    p.add_argument("--ny", type=int, default=512)
    p.add_argument("--nz", type=int, default=64)
    p.add_argument("--streaming", default="ab", choices=("ab", "aa", "et", "slbm"))
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--trace",
        action="store_true",
        help="additionally dump the launch-order trace table (one line per launch)",
    )
    a = p.parse_args()

    ti.init(
        arch=probe.resolve_arch(a.arch),
        default_fp=ti.f32,
        offline_cache=True,
        advanced_optimization=True,
        kernel_profiler=True,
    )
    resolved = probe.check_runtime_arch(a.arch)
    therm = probe.thermal_check()

    lb, cells = build(a)
    for _ in range(a.warmup):
        lb.step()
    ti.profiler.clear_kernel_profiler_info()
    for _ in range(a.steps):
        lb.step()
    ti.sync()

    raw_table = capture_kernel_table()
    kernels = parse_kernel_table(raw_table)
    raw_trace = ""
    if a.trace:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ti.profiler.print_kernel_profiler_info("trace")
        raw_trace = buf.getvalue()
    total = sum(row["total_time_ms"] for row in kernels) or 1.0
    kernels.sort(key=lambda row: row["total_time_ms"], reverse=True)
    report = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "arch_requested": a.arch,
        "arch_resolved": resolved,
        "taichi_version": ti.__version__,
        "format": a.format,
        "streaming": a.streaming,
        "grid": {"nx": a.nx, "ny": a.ny, "nz": a.nz if a.format == "3d" else 1, "cells": cells},
        "steps_profiled": a.steps,
        "warmup_steps": a.warmup,
        "instrumented": True,
        "thermal": therm,
        "kernels": kernels,
        "kernels_total_time_ms": round(total, 4),
        "ms_per_step_instrumented": round(total / a.steps, 4),
        "mlups_instrumented": round(cells * a.steps / (total * 1.0e3), 2),
        "raw_table": raw_table,
        "raw_trace": raw_trace,
        "note": (
            "kernel_profiler adds CUDA-event overhead per kernel; use share_pct for "
            "relative weight only, never as an absolute GPU speed number (R59/R34)."
        ),
    }
    out = os.path.join(REPO, a.out) if not os.path.isabs(a.out) else a.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(
        f"format={a.format} streaming={a.streaming} arch={resolved} cells={cells} "
        f"steps={a.steps} instrumented_ms/step={report['ms_per_step_instrumented']} "
        f"thermal={therm['verdict']}"
    )
    for row in kernels:
        print(f"  {row['share_pct']:6.2f}%  {row['avg_ms']:9.4f} ms  x{row['count']:<5d} {row['name']}")
    if raw_trace:
        order = []
        for line in raw_trace.splitlines():
            m = _ROW.match(line.strip())
            if m:
                order.append(m.group(7).strip())
        print("launch order (one step window): " + " -> ".join(order))
    print(f"evidence: {os.path.relpath(out, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
