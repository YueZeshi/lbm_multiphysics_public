"""Does the outlet seed (face's own vs inboard neighbour) change ANYTHING?

Three regimes on the repo fixture (tests/axisym/test_ax_scalar_open_outflow.py
::_duct), all reported as a single number each:

  rest + uniform field, production zeroGradient inlet
      -> the fixed-point property; the only criterion that separates closures
         when nothing is flowing.
  clean-inlet through-flow, u_in = 0.02, inlet_c = 0
      -> the flush regime; the parked claim is I/I0 = 0.1834.
  through-flow with the PRODUCTION inlet (zeroGradient, recycles its own
  products)
      -> the regime every archived ax leg actually ran in.

Prints one block per regime; ASCII only (Windows console is GBK).

    python scripts/experiments/ax_openface_seed_ab.py [--steps 400]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "axisym"))

import taichi as ti  # noqa: E402
from test_ax_scalar_open_outflow import _duct, _inventory  # noqa: E402


def ratio(open_z_scalar: bool, incoming_only: bool, steps: int,
          u_in: float, inlet_c) -> float:
    s = _duct(open_z_scalar, u_in=u_in, inlet_c=inlet_c,
              incoming_only=incoming_only)
    i0 = _inventory(s)
    for _ in range(steps):
        s.step()
    return _inventory(s) / i0


REGIMES = [
    ("rest + uniform field (production inlet)", 0.0, None, 400),
    ("clean-inlet through-flow, u_in = 0.02", 0.02, 0.0, 1600),
    ("through-flow, production inlet", 0.02, None, 1600),
]
ARMS = [
    ("openZ OFF         ", False, False),
    ("openZ ON          ", True, False),
    ("openZ ON + #18 ON ", True, True),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0,
                    help="override the per-regime step count")
    args = ap.parse_args()
    ti.init(arch=ti.x64, default_fp=ti.f32, advanced_optimization=False,
            offline_cache=True)

    for name, u_in, inlet_c, steps in REGIMES:
        n = args.steps or steps
        print(f"\n== {name}  ({n} steps) ==")
        for label, ozs, inc in ARMS:
            try:
                print(f"  {label}  I/I0 = {ratio(ozs, inc, n, u_in, inlet_c):.6f}")
            except Exception as exc:                    # noqa: BLE001
                print(f"  {label}  RAISED {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
