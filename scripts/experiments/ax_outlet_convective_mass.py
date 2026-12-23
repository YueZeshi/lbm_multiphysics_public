"""Does ax's `outlet_convective` conserve mass?  Empty tube, no porous at all.

Measured in the ladder run: with `outlet_convective` an EMPTY 20 mm tube drifts
to rho ~ 1.09 and the span within the tube is 0.019, whereas `outlet_pressure`
held it at 1.000000..1.014806.  With `eos: incompressible` a density that
neither stays at its initial value nor stays uniform is a contradiction, so the
outlet must be either leaking or accumulating.

`outlet_convective` is the only BC that imposes NO pressure reference: _flow.py
copies rho AND u from the inboard neighbour, so nothing anchors the level.  This
quantifies the drift rate and checks whether it plateaus.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

NU_PHYS = 1.5e-5
U_PHYS = 0.02
DX = 1.138e-4
DT = 6.5703e-5


def build(outlet: str, lz: float = 0.020):
    from LBM.run.runner import SimulationRunner

    up = ({"type": "outlet_convective"} if outlet == "outlet_convective"
          else {"type": "outlet_pressure", "rho": 1.0})
    cfg = {
        "basic": {"units": "si", "name": "outletcheck", "dimension": 2,
                  "axisym": True, "arch": "cpu", "type": "configuration",
                  "collision": "bgk", "streaming": "ab"},
        "module": {"flow": True, "porous_media": False, "temperature": False,
                   "chemistry": False, "radiation": False},
        "spaceControl": {"geometry": [0.015, lz], "DX": DX},
        "timeControl": {"startTime": 0, "endTime": 1.0, "DT": DT},
        "flowProperties": {"eos": "incompressible",
                           "viscosity": {"type": "constant", "value": NU_PHYS}},
        "boundaryCondition": {
            "left": {"flow": {"type": "symmetric"}},
            "right": {"flow": {"type": "wall"}},
            "down": {"flow": {"type": "inlet", "velocity": [0.0, U_PHYS]}},
            "up": {"flow": up},
        },
        "outputControl": {"vtk": {"interval": 1e8, "path": "runs/vtk_oc", "LOD": 1,
                                  "clear": False},
                          "log": {"interval": 1e8, "LOD": 1},
                          "snapshot": {"interval": 1e8, "path": "runs/s.yaml"}},
        "initialCondition": {"flow": {"rho": 1.0, "velocity": [0.0, 0.0, 0.0]}},
    }
    log = logging.getLogger("oc")
    log.addHandler(logging.NullHandler())
    r = SimulationRunner(cfg, log)
    r._load_all(False)
    r._load_initial(None)
    r.lb.init_simulation()
    return r.lb


def run(outlet: str, steps: int = 120000) -> None:
    lb = build(outlet)
    print(f"--- {outlet}   nr={lb.nr} nz={lb.nz} ---")
    prev = None
    for n in range(1, steps + 1):
        lb.step()
        if n % 20000 == 0 or n == 1:
            rho = lb.rho.to_numpy()
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"  step {n}: NON-FINITE")
                return
            mean = float(rho.mean())
            slope = "" if prev is None else f"  d(mean)/20000 = {mean-prev:+.3e}"
            print(f"  step {n:6d} ({n*DT:7.3f} s): rho mean={mean:.6f} "
                  f"min={float(rho.min()):.6f} max={float(rho.max()):.6f} "
                  f"span={float(rho.max()-rho.min()):.3e}  "
                  f"|v|max={np.abs(v).max():.5f}{slope}")
            prev = mean


def main() -> int:
    run("outlet_pressure")     # control: pins rho = 1.0 at the outlet
    print()
    run("outlet_convective")   # the user's open boundary
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
