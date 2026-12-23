"""Rest-fixed-point A/B for the ax open z-face scalar closure.

The property under test: on a UNIFORM field at REST, an open face must be an
exact fixed point -- the domain inventory I = 2*pi*sum_q,ij H_q must not move.
This is the only criterion that separates the outlet closures when nothing is
flowing; under throughflow every closure moves I, so it cannot discriminate.

Reuses the repo fixture verbatim (tests/axisym/test_ax_scalar_open_outflow.py
::_duct / _inventory) so the reading is comparable with that module's own legs
and with CONTRIBUTING.md's recorded 0.9418 -- the stock probe
(scripts/probe/ax_scalar_tracer_flush_probe.py) reads 1.0000 on BOTH trees and
therefore cannot see the change at all.

    python scripts/experiments/ax_openface_rest_fixed_point.py [--steps 400]

Prints one row per arm; ASCII only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "axisym"))

import taichi as ti  # noqa: E402
from test_ax_scalar_open_outflow import _duct, _inventory  # noqa: E402


def run(open_z_scalar: bool, incoming_only: bool, steps: int) -> float:
    s = _duct(open_z_scalar, u_in=0.0, inlet_c=None,
              incoming_only=incoming_only)
    i0 = _inventory(s)
    for _ in range(steps):
        s.step()
    return _inventory(s) / i0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    args = ap.parse_args()

    ti.init(arch=ti.x64, default_fp=ti.f32, advanced_optimization=False,
            offline_cache=True)

    arms = [
        ("openZ OFF            ", False, False),
        ("openZ ON             ", True, False),
        ("openZ ON + #18 ON    ", True, True),
    ]
    print(f"uniform tracer, u_in = 0, rest, {args.steps} steps")
    print("  I/I0 must be 1.000000 for an exact fixed point")
    for label, ozs, inc in arms:
        try:
            ratio = run(ozs, inc, args.steps)
            flag = "FIXED POINT" if abs(ratio - 1.0) < 1e-4 else "drifts"
            print(f"  {label}  I/I0 = {ratio:.6f}   {flag}")
        except Exception as exc:                        # noqa: BLE001
            print(f"  {label}  RAISED {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
