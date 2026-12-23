"""Temporary probe: break the 3D step cost down into its sub-kernels.

Role: diagnose why the 843k-cell 3D park6 twin costs ~0.06-0.1 s/step on both CPU
      and CUDA (suspected fixed per-step overhead rather than per-cell work).

Callers: manual (this experiment, ``tests/docs/experiments/park6_3d_2026-11-01``).

Usage::

    python scripts/experiments/_park6_3d_step_profile.py -c configs/... --arch cuda
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import taichi as ti  # noqa: E402

from LBM.config import load_config  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402


def timeit(name: str, fn, n: int) -> float:
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    ti.sync()
    dt = (time.perf_counter() - t0) / n
    print(f"  {name:34s} {dt * 1e3:9.3f} ms/step")
    return dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--arch", default="cuda")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warm", type=int, default=5)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger("profile")

    cfg = load_config(Path(args.config), plain=True)
    cfg["basic"]["arch"] = args.arch
    runner = SimulationRunner(cfg, log)
    runner.mode = "verify"
    runner._load_all()
    lb = runner.lb
    lb.init_simulation()
    for _ in range(args.warm):
        lb.step()
    ti.sync()

    n = args.steps
    print(f"\narch={args.arch}  grid={lb.nx}x{lb.ny}x{lb.nz}  steps median of {n}")
    total = timeit("lb.step() [full]", lb.step, n)

    parts: list[tuple[str, float]] = []
    calls = [
        ("update_temperature_BCs", lambda: lb.update_temperature_BCs(lb.t[None])),
        ("update_bc", lambda: lb.update_bc(lb.t)),
        ("ab_step_fluid", lb.ab_step_fluid),
        ("step_ab_solid_stream", lb.step_ab_solid_stream),
        ("step_ab_macro_scalar", lb.step_ab_macro_scalar),
        ("step_ab_bc_tail", lb.step_ab_bc_tail),
    ]
    for name, fn in calls:
        parts.append((name, timeit(name, fn, n)))
    parts.append(("maybe_refresh_evolution", timeit(
        "maybe_refresh_evolution", lb.maybe_refresh_evolution, n)))
    parts.append(("ti.sync only", timeit("ti.sync only", lambda: None, n)))

    accounted = sum(v for k, v in parts if k != "ti.sync only")
    print(f"\n  accounted {accounted * 1e3:9.3f} ms of {total * 1e3:.3f} ms "
          f"({100.0 * accounted / total:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
