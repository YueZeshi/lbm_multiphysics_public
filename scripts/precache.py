#!/usr/bin/env python3
"""Precompile common solver configurations into Taichi's offline kernel cache.

Taichi JIT-compiles kernels on first call per process; results persist in the
offline kernel cache (~/.cache/taichi, default ON). Running this script once
warms the cache for the common LBM2D configurations (flow/full × f32/f64), so
subsequent `lbm -c case.yaml` runs and pytest sessions skip the first-compile
cost (LBM2D ~2-5 s per config; LBM3D 300-900 s per config — add LBM3D below
if needed, but expect a long first run).

Usage:
    python scripts/precache.py            # f32 + f64 (subprocesses)
    python scripts/precache.py --fp f64   # single precision
    make precache

The grid is deliberately small: Taichi kernel compilation is shape-agnostic
(loops read field.shape at runtime), so kernels compiled on a 50x25 grid are
reused by any grid size.
"""
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SNIPPET_2D = """
import sys
sys.path.insert(0, {root!r})
import taichi as ti
from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

fp = ti.f64 if {fp!r} == "f64" else ti.f32
ti.init(arch=ti.cpu, default_fp=fp, offline_cache=True, log_level=ti.ERROR)
for full in (False, True):
    lb = LBM2DSolver(0.1, 0.05, 1, 0.001, 0.0001, "precache", full, full, full, full)
    for f in range(4):
        lb.set_BC(f, BC_FLOW.periodic)
    lb.set_viscosity(0.1)
    lb.init_simulation()
    lb.step()  # JIT all kernels for this configuration
    lb.step()
    print("precache ok:", {fp!r}, "full=" + str(full))
"""

_SNIPPET_3D = """
import sys
sys.path.insert(0, {root!r})
import taichi as ti
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW

fp = ti.f64 if {fp!r} == "f64" else ti.f32
ti.init(arch=ti.cpu, default_fp=fp, offline_cache=True, log_level=ti.ERROR)
for full in (False, True):
    lb = LBM3DSolver(0.024, 0.012, 0.004, 0.001, 0.0001, "precache3d",
                     full, full, full, full)
    for f in range(6):
        lb.set_BC(f, BC_FLOW.periodic)
    lb.set_viscosity(0.1)
    lb.init_simulation()
    lb.step()
    lb.step()
    print("precache3d ok:", {fp!r}, "full=" + str(full))
"""


def _run(snippet: str, fp: str) -> float:
    t0 = time.perf_counter()
    code = snippet.format(root=_ROOT, fp=fp)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=_ROOT)
    return time.perf_counter() - t0


def main() -> int:
    fp = sys.argv[sys.argv.index("--fp") + 1] if "--fp" in sys.argv else None
    fps = [fp] if fp else ["f32", "f64"]
    for fp in fps:
        if fp not in ("f32", "f64"):
            print(f"unknown precision: {fp}", file=sys.stderr)
            return 2
        print(f"precache LBM2D {fp} ...")
        print(f"  done in {_run(_SNIPPET_2D, fp):.1f} s")
        if "--3d" in sys.argv:
            print(f"precache LBM3D {fp} ... (first compile ~30 s per config)")
            print(f"  done in {_run(_SNIPPET_3D, fp):.1f} s")
    print("offline kernel cache warmed — subsequent runs skip first-compile JIT.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
