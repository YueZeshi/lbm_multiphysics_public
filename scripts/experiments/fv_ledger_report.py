"""Report the face-flux solid ledger of one leg: booked joules vs stored enthalpy.

Role:
    Thin CLI that builds one case through ``SimulationRunner`` (the same path as
    ``LBM.app.run_case``) and prints the Q4 ledger at the end: the joules the solver booked on
    the solid through ``dS`` (``booked_energy``) and the enthalpy the conservative operator
    stores before and after the leg (``enthalpy``).  Audits 5.66.5 / 5.68.6 / 5.69 need both
    sides in one place; without them a leg can only be compared by its X column, which mixes
    gas exchange, radiation and reaction heat into one number.
Callers:
    Acceptance legs (``python scripts/experiments/fv_ledger_report.py <case>.yaml``);
    ``docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md`` names the readings.
"""
from __future__ import annotations

import argparse
import logging
import sys

from LBM.config import load_config
from LBM.run.runner import SimulationRunner
from LBM.util.flag import STREAMING_MODEL


def _adapter(lb, floor):
    """Build the format adapter (3D / axial) without stepping the solver."""
    mod = type(lb).__module__
    if "LBM_ax" in mod:
        from LBM.LBM_ax._solid_fv_ax import SolidFvConductionAxAdapter

        return SolidFvConductionAxAdapter(lb, floor)
    if "LBM3D" in mod:
        from LBM.LBM3D._solid_fv import SolidFvConduction3D

        return SolidFvConduction3D(lb, floor)
    raise SystemExit("no face-flux adapter for " + type(lb).__name__)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "config",
        help="case .yaml/.yml/.json with AB thermal solid "
             "(solidConduction: faceFlux is a compatibility no-op)",
    )
    ap.add_argument("--mode", default="production", choices=["production", "verify"])
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s",
                        stream=sys.stdout)
    cfg = load_config(args.config)
    name = cfg.get("basic", {}).get("name", args.config)
    runner = SimulationRunner(cfg, logging.getLogger("fv_ledger"))
    runner.mode = args.mode
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    if not (hasattr(lb, "solid_fv_step") and lb.temperature
            and getattr(lb, "streaming_model", None) == STREAMING_MODEL.AB):
        print("NO FV ADAPTER for " + name + ": not an AB thermal face-flux leg")
        return 2
    lb.init_simulation()
    lb.solid_fv = _adapter(lb, lb.solid_conduction_floor_factor)
    lb.solid_fv.seed()
    lb.solid_fv.refresh()
    lb.solid_fv.op.prepare()
    stored0 = lb.solid_fv.enthalpy()
    end = float(cfg.get("timeControl", {}).get("endTime", 0.0))
    n_steps = max(1, int(round(end / float(lb.dt))))
    for _ in range(n_steps):
        lb.step()
    fv = lb.solid_fv
    booked = fv.booked_energy()
    stored = fv.enthalpy()
    t_end = float(lb.t[None])
    de = stored - stored0
    rate = booked / t_end if t_end > 0.0 else float("nan")
    print("LEDGER %s: t=%.4f s booked=%.6e J stored=%.6e J stored0=%.6e J dE=%.6e J"
          % (name, t_end, booked, stored, stored0, de))
    print("   ratio dE/booked=%.6f n_sub=%d rate=%.6e J/s" % (de / booked if booked else float("nan"),
                                                             fv.n_sub, rate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
