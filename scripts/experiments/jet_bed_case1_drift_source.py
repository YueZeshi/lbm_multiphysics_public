"""Where is the cold spot, and what does the drift scale with?

THE QUESTION (user): "so flow causes anomalous cooling through scalar transport?
What is the root cause, and can it be fixed?"

What is established so far, by measurement rather than argument:
  * the isothermal floor is EXACT with no flow (299.9999..300.0001) and drifts
    with flow;
  * removing the porous bed does not remove the drift, so the porous coupling is
    not the cause;
  * the drift fits ~2000*u_lu^2 K per 100 s across 12 lattices and 4 velocities;
  * AND -- the reading that reframes it -- in the empty-tube arm TF max stayed at
    exactly 300.0000 while only TF min fell.  That is a LOCAL undershoot, not a
    bulk cooling, and a local undershoot points at a boundary or at a
    velocity-gradient term rather than at a uniform advection error.

THREE CANDIDATE MECHANISMS, ONE DISCRIMINATING RUN EACH
  1. The D2Q5 scalar equilibrium g_q = w_q*phi*(1 + 2 e_q.u) cannot represent the
     phi*u*u second moment.  The resulting error term is proportional to the
     VELOCITY GRADIENT, so a plug flow (grad u = 0) must be clean while a
     no-slip wall drifts.
     TEST: replace the no-slip wall with `symmetric`, which removes the shear and
     leaves a uniform plug flow at the SAME u_lu.
  2. A source-shaped scheme error proportional to phi.
     TEST: run the identical case with phi = 600 K instead of 300 K.  A source
     term scales the DRIFT with phi; a boundary artefact largely does not.
  3. The open-z outlet closure.
     TEST: already partly done (arm C of the earlier probe made it worse, closed
     outlet made it better), so it contributes but is not the origin.

Each arm also prints WHERE the minimum sits and the radial/axial profiles, because
"the min moved" and "the whole field sagged" are different diagnoses.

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


def arm(label: str, mutate, dx: float, dt: float, seconds: float,
        u_in: float) -> None:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    # LANE PIN: every reading this instrument produced was taken on the ARCHIVED
    # FIRST-order open-face scalar rebuild (`flowProperties.openZScalarSecondOrder`,
    # added and since armed in the case config). Stated here instead of
    # inherited, because an A/B against an archived number silently changes lanes when
    # a default moves (AGENTS: 一切对照腿显式钉位).
    cfg.setdefault("flowProperties", {})["openZScalarSecondOrder"] = False
    cfg["spaceControl"]["DX"] = dx
    cfg["timeControl"]["DT"] = dt
    cfg["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, u_in]
    cfg["boundaryCondition"]["right"]["thermalFluid"] = {
        "type": "fixedValue", "value": 300.0}
    cfg["boundaryCondition"]["right"]["thermalSolid"] = {
        "type": "fixedValue", "value": 300.0}
    cfg["radiationProperties"] = {"type": "none"}
    cfg["module"]["radiation"] = False
    mutate(cfg)
    cfg["outputControl"] = {
        "vtk": {"interval": 1e8, "path": str(ROOT / "_tmp" / "loc" / "vtk"),
                "LOD": 1, "clear": False},
        "log": {"interval": 1e8, "LOD": 1},
        "snapshot": {"interval": 1e8, "path": str(ROOT / "_tmp" / "loc" / "s.yaml")},
    }
    cfg.pop("sampling", None)

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("loc")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    phi0 = float(cfg["initialCondition"]["thermal"]["TF"])
    trf = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]
    lo, hi = float(trf[0]), float(trf[1])

    for n in range(1, int(seconds / dt) + 1):
        lb.step()
        if n % 2000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                print(f"  {label:44s} NaN at step {n}")
                return

    TF = lo + lb.TF.S.to_numpy().astype(np.float64) * (hi - lo)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    u_lu = u_in * dt / dx
    imin, jmin = np.unravel_index(np.argmin(TF), TF.shape)
    print(f"  {label}")
    print(f"      u_lu={u_lu:.4f}  |v|max={np.abs(v).max():.5f}  "
          f"phi0={phi0:.0f}")
    print(f"      TF min={TF.min():9.4f} at (r={imin*dx*1e3:.2f} mm, "
          f"z={jmin*dx*1e3:.1f} mm)   max={TF.max():9.4f}   "
          f"mean={TF.mean():9.4f}")
    print(f"      drift = {phi0 - TF.min():.4f} K")
    # radial profile at mid-z, axial profile at mid-r
    jm = lb.nz // 2
    im = lb.nr // 2
    rad = " ".join(f"{TF[i, jm] - 300.0:+.3f}" for i in range(0, lb.nr, max(1, lb.nr // 8)))
    axs = " ".join(f"{TF[im, j] - 300.0:+.3f}" for j in range(0, lb.nz, max(1, lb.nz // 10)))
    print(f"      radial dTF at z=mid : {rad}")
    print(f"      axial  dTF at r=mid : {axs}")
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=1.4e-3)
    ap.add_argument("--dt", type=float, default=1.0e-2)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--u", type=float, default=0.01)
    args = ap.parse_args()
    dx, dt, u = args.dx, args.dt, args.u

    print(f"lattice DX={dx:g} DT={dt:g} u={u}  (u_lu={u*dt/dx:.4f}); "
          f"{args.seconds:.0f} s isothermal, empty tube unless stated")
    print()

    def empty(c):
        c["initialCondition"].pop("solid", None)
        c.pop("geometry", None)
        c["module"]["porous_media"] = False

    def empty_slip(c):
        empty(c)
        # BOTH faces symmetric: no wall shear, so grad(u) = 0 and the profile
        # stays a plug.  Same u_lu as the baseline.
        c["boundaryCondition"]["right"]["flow"] = {"type": "symmetric"}

    def phi600(c):
        empty(c)
        c["initialCondition"]["thermal"] = {"T": 600, "TF": 600, "TS": 600}
        for f in ("down",):
            c["boundaryCondition"][f]["thermalFluid"] = {
                "type": "fixedValue", "value": 600.0}
        c["boundaryCondition"]["right"]["thermalFluid"] = {
            "type": "fixedValue", "value": 600.0}

    arm("1 BASELINE  empty tube, no-slip wall, phi=300",
        empty, dx, dt, args.seconds, u)
    arm("2 PLUG FLOW  both faces symmetric (grad u = 0)",
        empty_slip, dx, dt, args.seconds, u)
    arm("3 SCALING   empty tube, no-slip, phi=600",
        phi600, dx, dt, args.seconds, u)
    arm("4 BED       with the porous bed, no-slip, phi=300",
        lambda c: None, dx, dt, args.seconds, u)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
