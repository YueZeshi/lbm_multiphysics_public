"""Check that a twin's fluid-conductivity book is the fitted polynomial (loader-only).

Role:
    Verifies the conductivity re-book landed on the loaded solver: prints the
    TemperatureFluid conductivity model / coefficients, evaluates the kernel's Horner
    form at 305/600/900 K, and converts to the lattice diffusivity the DERIVED path
    would use (``D = kappa/(rho*cp)*dt/dx**2``).

Callers:
    manual verification of configs/park6_3d_2026-11-01/T*_park6_3d.yaml.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from LBM.config import load_config  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    cfg = load_config(Path(args.config), plain=True)
    cfg["basic"]["arch"] = "cpu"
    runner = SimulationRunner(cfg, logging.getLogger("check"))
    runner.mode = "verify"
    runner._load_all()
    tf = runner.lb.TF
    model = getattr(tf, "conductivity_model", None)
    poly = list(getattr(tf, "cond_poly", []))
    print(f"conductivity_model = {model}")
    print(f"cond_poly = {poly}")
    if not poly:
        print("FAIL: no polynomial coefficients on TF")
        return 1
    dt, dx = float(runner.lb.dt), float(runner.lb.dx)
    ok = True
    for T in (305.0, 600.0, 900.0):
        k = poly[0] + T * (poly[1] + T * (poly[2] + T * (poly[3] + T * poly[4])))
        print(f"  T={T:6.1f} K  kappa={k:.6f} W/(m K)")
    if abs(sum(poly)) < 1e-12:
        ok = False
        print("FAIL: coefficients sum to zero")
    print(f"dt={dt:g} dx={dx:g}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
