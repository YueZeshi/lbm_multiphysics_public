"""Why does the bed axis fall BELOW its 300 K initial condition?

Case 1, 200 s:  furnace 350 K, near-wall TF 350.00 K (following correctly), but
    TF bed axis = 294.17 K    TS bed axis = 294.82 K
The gas enters at 300 K, the bed starts at 300 K, and the wall is HEATING.  There
is no cold source anywhere, so a bed interior 6 K below its initial condition --
growing with time -- is a defect signal, not physics.

Three candidates, separable by one change each:
  A. the scalar scheme itself, at this lattice.  alpha_fluid_LU = alpha*DT/DX^2 =
     0.428, which is near the D2Q5 diffusive edge (leg 2's coarsened lattice ran
     0.507, but that case had a different balance).  Test: drop DT 4x, which drops
     alpha_LU 4x, and see whether the cooling shrinks.
  B. the RADIATION term.  It is the only sink-shaped term in the case.  Test:
     radiationProperties.type = none.
  C. the wall / exchange.  Test: hold the wall at 300 K (no ramp), so the whole
     case is isothermal and any drift is unambiguously numerical.

The cleanest first test is C: an ISOTHERMAL case must stay at 300 K to machine
precision.  Whatever it does is the floor, and A and B are only interesting above
that floor.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

CFG = ROOT / "configs" / "studies" / "jet_bed_case1_ramp.yaml"


def run(label: str, mutate, seconds: float = 200.0) -> None:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    mutate(cfg)
    cfg["outputControl"] = {
        "vtk": {"interval": 1e8, "path": str(ROOT / "_tmp" / "iso" / "vtk"),
                "LOD": 1, "clear": False},
        "log": {"interval": 1e8, "LOD": 1},
        "snapshot": {"interval": 1e8, "path": str(ROOT / "_tmp" / "iso" / "s.yaml")},
    }
    cfg.pop("sampling", None)

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("iso")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    dx = float(cfg["spaceControl"]["DX"])
    dt = float(cfg["timeControl"]["DT"])
    af = float(cfg["thermalPropertiesFluid"]["thermalDiff"]["value"])
    n_steps = int(round(seconds / dt))
    jr = min(max(int(round(0.015 / dx)), 0), lb.nz - 1)
    trf = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]
    trs = cfg["thermalPropertiesSolid"]["normalize"]["Trange"]
    lo_f, hi_f = float(trf[0]), float(trf[1])
    lo_s, hi_s = float(trs[0]), float(trs[1])

    print(f"--- {label} ---")
    print(f"  DT={dt:g}  alpha_fluid_LU={af*dt/dx**2:.4f}  "
          f"ramps={len(runner.ramps)}  steps={n_steps}")
    for n in range(1, n_steps + 1):
        if n % 10 == 0 or n == 1:
            runner._apply_ramps(lb)
        lb.step()
    TF = lo_f + lb.TF.S.to_numpy().astype(np.float64) * (hi_f - lo_f)
    TS = lo_s + lb.TS.S.to_numpy().astype(np.float64) * (hi_s - lo_s)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    print(f"  TF field  min={TF.min():9.4f} max={TF.max():9.4f} "
          f"mean={TF.mean():9.4f}")
    print(f"  TS field  min={TS.min():9.4f} max={TS.max():9.4f} "
          f"mean={TS.mean():9.4f}")
    print(f"  TF(r=0, bed z)   = {TF[0, jr]:9.4f}")
    print(f"  TS(r=0, bed z)   = {TS[0, jr]:9.4f}")
    print(f"  TF(r=wall, bed z)= {TF[lb.nr-1, jr]:9.4f}")
    print(f"  |v|max = {np.abs(v).max():.5f}   finite={np.all(np.isfinite(v))}")
    print()


def main() -> int:
    # C: fully isothermal -- no ramp, no radiation.  Anything off 300 K here is
    #    unambiguously numerical.
    def isothermal(c):
        for face in ("right",):
            c["boundaryCondition"][face]["thermalFluid"] = {
                "type": "fixedValue", "value": 300.0}
            c["boundaryCondition"][face]["thermalSolid"] = {
                "type": "fixedValue", "value": 300.0}
        c["radiationProperties"] = {"type": "none"}
        c["module"]["radiation"] = False
    run("C  ISOTHERMAL 300 K (no ramp, no radiation)", isothermal)

    # B: the real ramp, but radiation off
    def no_rad(c):
        c["radiationProperties"] = {"type": "none"}
        c["module"]["radiation"] = False
    run("B  ramp, radiation OFF", no_rad)

    # A: the real case at 4x finer DT -> alpha_LU 4x smaller
    def finer(c):
        c["timeControl"]["DT"] = float(c["timeControl"]["DT"]) / 4.0
    run("A  ramp + radiation, DT/4 (alpha_fluid_LU 4x smaller)", finer)

    # and the real case for reference
    run("REF  ramp + radiation, as configured", lambda c: None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
