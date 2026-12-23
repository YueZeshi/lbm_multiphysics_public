"""Which part of the case makes the isothermal floor drift?

The gate showed a uniform 300 K field drifting DOWN on every stable lattice
tested (0.73 K at DT 1.25e-3 up to 12.1 K at DT 5e-3).  No cold source exists in
the case -- inlet 300, wall 300, initial 300 -- so the scheme is undershooting.

Three single-variable arms at one fixed lattice, cheapest stable first:

    A  bed present, as configured              (the baseline that drifts)
    B  NO bed at all -- empty tube             isolates the porous/scalar coupling
    C  bed present, openZScalarBC OFF          isolates the outlet closure
    D  bed present, outlet changed to wall     isolates the outlet entirely

If B is clean the porous coupling is implicated; if C is clean it is the open-z
closure; if B and C both drift, it is the scalar scheme or the inlet.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
CFG = ROOT / "configs" / "studies" / "jet_bed_case1_ramp.yaml"


def arm(label: str, mutate, dx: float, dt: float, seconds: float) -> None:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    # LANE PIN: every reading this instrument produced was taken on the ARCHIVED
    # FIRST-order open-face scalar rebuild (`flowProperties.openZScalarSecondOrder`,
    # added and since armed in the case config). Stated here instead of
    # inherited, because an A/B against an archived number silently changes lanes when
    # a default moves (AGENTS: 一切对照腿显式钉位).
    cfg.setdefault("flowProperties", {})["openZScalarSecondOrder"] = False
    cfg["spaceControl"]["DX"] = dx
    cfg["timeControl"]["DT"] = dt
    cfg["boundaryCondition"]["right"]["thermalFluid"] = {
        "type": "fixedValue", "value": 300.0}
    cfg["boundaryCondition"]["right"]["thermalSolid"] = {
        "type": "fixedValue", "value": 300.0}
    cfg["radiationProperties"] = {"type": "none"}
    cfg["module"]["radiation"] = False
    mutate(cfg)
    cfg["outputControl"] = {
        "vtk": {"interval": 1e8, "path": str(ROOT / "_tmp" / "dsp" / "vtk"),
                "LOD": 1, "clear": False},
        "log": {"interval": 1e8, "LOD": 1},
        "snapshot": {"interval": 1e8, "path": str(ROOT / "_tmp" / "dsp" / "s.yaml")},
    }
    cfg.pop("sampling", None)

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("dsp")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    for n in range(1, int(seconds / dt) + 1):
        lb.step()
        if n % 2000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"  {label:38s} NaN at step {n}")
                return

    trf = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]
    lo, hi = float(trf[0]), float(trf[1])
    TF = lo + lb.TF.S.to_numpy().astype(np.float64) * (hi - lo)
    TS = lo + lb.TS.S.to_numpy().astype(np.float64) * (hi - lo)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    u_lu = 0.01 * dt / dx
    print(f"  {label:38s} TFmin={TF.min():9.4f}  TFmax={TF.max():9.4f}  "
          f"TSmin={TS.min():9.4f}  |v|max={np.abs(v).max():8.5f}  "
          f"(u_lu {u_lu:.4f}, ratio {np.abs(v).max()/u_lu:.2f})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=1.4e-3)
    ap.add_argument("--dt", type=float, default=1.0e-2)
    ap.add_argument("--seconds", type=float, default=100.0)
    args = ap.parse_args()

    print(f"lattice DX={args.dx:g} DT={args.dt:g}  (the cheap stable candidate)")
    arm("A  bed present, as configured", lambda c: None, args.dx, args.dt,
        args.seconds)
    arm("B  NO bed (empty tube)", _no_bed, args.dx, args.dt, args.seconds)
    arm("C  bed, openZScalarBC OFF", _no_openz, args.dx, args.dt, args.seconds)
    arm("D  bed, outlet = wall (closed)", _closed_outlet, args.dx, args.dt,
        args.seconds)
    arm("E  bed, inlet velocity = 0 (no flow)", _no_flow, args.dx, args.dt,
        args.seconds)
    return 0


def _no_bed(c):
    c["initialCondition"].pop("solid", None)
    c.pop("geometry", None)
    c["module"]["porous_media"] = False


def _no_openz(c):
    c["flowProperties"]["openZScalarBC"] = False


def _closed_outlet(c):
    c["boundaryCondition"]["up"]["flow"] = {"type": "wall"}


def _no_flow(c):
    c["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, 0.0]


if __name__ == "__main__":
    raise SystemExit(main())
