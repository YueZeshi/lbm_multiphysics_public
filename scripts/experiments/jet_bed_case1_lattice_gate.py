"""The isothermal floor as a LATTICE ACCEPTANCE GATE, swept over candidates.

WHY THIS EXISTS
---------------
Two failures on the first case-1 lattice (DX 5e-4, DT 5e-3, Dc 3.2e6):
    * the ISOTHERMAL arm (uniform 300 K, no ramp, no radiation, no gradient)
      fell to 285 K with |v|max 0.29433 against an inlet u_lu of 0.100;
    * lowering Dc to 5.5e5 -- the obvious fix for the Darcy density demand --
      made the SAME isothermal case go NaN.
So the strong drag was MASKING an instability rather than the lattice being
sound, and tuning one coefficient at a time cannot find the answer.

The acceptance criterion is the cleanest one available and it needs no reference
solution: A UNIFORM 300 K FIELD WITH NO GRADIENT MUST STAY AT 300 K.  Anything
else is the scheme, full stop.  This sweeps candidate lattices and reports the
floor for each, so the choice is made against a gate rather than by reasoning
about stability bounds that this session has already guessed wrong once.

Candidates are built from the two constraints that are known analytically:
    compressibility:  d(rho) = 0.288*u*(DT/DX)^2 <= 0.05
    scalar diffusion: alpha_fluid_LU = alpha_f*DT/DX^2 -- limit NOT known, which
                      is exactly why the floor is measured rather than bounded

ASCII output only (Windows console is GBK).

RUN IT TWICE. `--face2` arms flowProperties.openZScalarSecondOrder, the
second-order form of the open-face scalar rebuild.  A first-order sweep's DRIFT
verdict is partly a verdict about that truncation, not only about DX/DT/u/Dc --
how much depends entirely on where u_face sits:

  DX 0.5 mm / DT 5e-3 / u 0.01 (u_lu 0.100, u_face 0.294 behind the bed):
      floor cold cell 291.45 K ON the outlet face column -> 297.27 K, interior
  DX 1 mm   / DT 5e-3 / u 0.001 (u_lu 0.005, u_face 0.0092) -- the lattice case 1
      now runs: -0.0884 K vs -0.0869 K, i.e. the closure order is INERT to 1.5 %
  same lattice, u 0.01 (u_lu 0.05, u_face 0.0956):
      -2.17 K at the outlet face column -> -1.02 K, interior

All numbers from scripts/experiments/jet_bed_case1_cooling_arms.py; full tables and
the reconciliation with the per-length deficit in
scripts/experiments/jet_bed_case1_floor_source.py:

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

NU = 1.5e-5
ALPHA_F = 2.14e-5
U = 0.01
TARGET_DRHO = 0.05
SECONDS = 200.0


def floor_for(dx: float, dt: float, dc: float, seconds: float,
              u: float = U, face2: bool = False) -> dict:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    cfg["spaceControl"]["DX"] = dx
    cfg["timeControl"]["DT"] = dt
    cfg["initialCondition"]["solid"]["bio"]["darcy"] = dc
    # THE INLET VELOCITY IS PART OF THE LATTICE HERE, and the first version of this
    # sweep forgot to set it: it varied DX and DT while u stayed at the config's
    # 0.01, so every candidate came out at u_lu = 0.05 and the labels claimed
    # 0.010.  u_lu = u*DT/DX depends on all three, so a sweep over two of them is
    # not a sweep over u_lu.
    cfg["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, u]
    # The directed-open z-face scalar closure rebuilds the arriving population;
    # to FIRST order in u it disagrees with the D2Q5 equilibrium the collision
    # relaxes toward by O(Ma^2), and that gap sits exactly at the face.  This
    # gate's own acceptance criterion (a uniform 300 K field must stay at
    # 300 K) is the cleanest measurement of it, so the sweep must be runnable
    # against BOTH forms or the lattice verdict silently belongs to one of them.
    # The case config already arms `openZScalarBC: true`; if that ever stops
    # being so, the loader RAISES on this key rather than accepting a declaration
    # that does nothing.
    cfg["flowProperties"]["openZScalarSecondOrder"] = bool(face2)
    cfg["boundaryCondition"]["right"]["thermalFluid"] = {
        "type": "fixedValue", "value": 300.0}
    cfg["boundaryCondition"]["right"]["thermalSolid"] = {
        "type": "fixedValue", "value": 300.0}
    cfg["radiationProperties"] = {"type": "none"}
    cfg["module"]["radiation"] = False
    cfg["outputControl"] = {
        "vtk": {"interval": 1e8, "path": str(ROOT / "_tmp" / "fl" / "vtk"),
                "LOD": 1, "clear": False},
        "log": {"interval": 1e8, "LOD": 1},
        "snapshot": {"interval": 1e8, "path": str(ROOT / "_tmp" / "fl" / "s.yaml")},
    }
    cfg.pop("sampling", None)

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("floor")
    log.addHandler(logging.NullHandler())
    try:
        runner = SimulationRunner(cfg, log)
        runner._load_all(False)
        runner._load_initial(None)
        lb = runner.lb
        lb.init_simulation()
    except Exception as exc:                            # noqa: BLE001
        return dict(ok=False, why=f"BUILD {type(exc).__name__}")

    for n in range(1, int(seconds / dt) + 1):
        lb.step()
        if n % 2000 == 0:
            v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
            if not np.all(np.isfinite(v)):
                return dict(ok=False, why=f"NaN at step {n}", tf_min=float("nan"),
                            vmax=float("nan"))

    trf = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]
    lo, hi = float(trf[0]), float(trf[1])
    TF = lo + lb.TF.S.to_numpy().astype(np.float64) * (hi - lo)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    nu_lu = NU * dt / dx**2
    # REPORTING BUG FIXED: this used the module constant U, not the `u` actually
    # passed in, so a sweep that varied the inlet velocity printed u_lu = 0.0500
    # on every row while |v|max showed the velocity really had changed.  A gate
    # that misreports its own independent variable is worse than no gate.
    u_lu = u * dt / dx
    beta = 0.40 * nu_lu * dc * dx**2
    d_rho = 3.0 * beta * u_lu * (5.0e-3 / dx)
    # The face velocity, not the imposed one: the closure error is O(u_face^2),
    # and the field's own maximum (vmax below) is elsewhere -- the blockaged jet.
    # Printing only `u_lu` is what let a case header record "Ma 0.173 is a real
    # relaxation" while the outlet column the closure actually reads ran at 0.29.
    uz = np.abs(v[..., 1])
    return dict(ok=True, tf_min=float(TF.min()), tf_max=float(TF.max()),
                vmax=float(np.abs(v).max()), u_lu=u_lu, nu_lu=nu_lu,
                alpha_lu=ALPHA_F * dt / dx**2, d_rho=d_rho,
                uz_min_face=float(uz[:, 0].max()),
                uz_out_face=float(uz[:, -1].max()),
                nr=lb.nr, nz=lb.nz, why="", u_in=u)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--face2", action="store_true",
                    help="arm flowProperties.openZScalarSecondOrder (the "
                         "second-order open-face scalar rebuild). Without it the "
                         "sweep measures the archived first-order closure, and a "
                         "DRIFT verdict may belong to that truncation rather than "
                         "to the lattice.")
    args = ap.parse_args()

    # SECOND SWEEP, aimed by the first one's result.  jet_bed_case1_floor_source.py
    # showed the drift is caused by the FLOW and nothing else:
    #     E  inlet velocity = 0   ->  TF 299.9999 .. 300.0001  (exact, |v|=0)
    #     B  empty tube, flow on  ->  TF min 295.82            (no bed involved)
    #     C  openZScalarBC OFF    ->  worse (289.62), so the outlet adds to it
    # and across the first sweep drift/u_lu^2 came out roughly constant at ~1000,
    # i.e. drift ~ 1000*u_lu^2 K -- the signature of a SECOND-ORDER advection
    # error.  So the lever is u_lu, not DX or Dc, and these candidates HOLD
    # u_lu = 0.01 by lowering u_in to 0.002 rather than by raising DT/DX.
    # u_lu = 0.01 should put the drift near 0.1 K, and at u = 0.002 the
    # compressibility demand relaxes to d(rho) = 0.288*0.002*(DT/DX)^2, which
    # leaves DT/DX free up to 5.
    candidates = [
        (1.0e-3, 5.0e-3, 3.2e6, 0.002, "u_lu 0.010: DX 1mm DT 5e-3"),
        (1.0e-3, 5.0e-3, 5.5e5, 0.002, "same, Dc lowered"),
        (5.0e-4, 2.5e-3, 3.2e6, 0.002, "u_lu 0.010: DX 0.5mm DT 2.5e-3"),
        (1.4e-3, 7.0e-3, 3.2e6, 0.002, "u_lu 0.010: DX 1.4mm DT 7e-3"),
        (2.0e-3, 1.0e-2, 3.2e6, 0.002, "u_lu 0.010: DX 2mm DT 1e-2"),
        (1.0e-3, 5.0e-3, 3.2e6, 0.004, "u_lu 0.020 (drift ~0.4 K expected)"),
        (1.0e-3, 5.0e-3, 3.2e6, 0.001, "u_lu 0.005 (drift ~0.03 K expected)"),
    ]

    print(f"isothermal floor after {args.seconds:.0f} s; a PASS needs "
          f"TF min == 300 K within 1e-3   "
          f"[open-face closure: {'second order' if args.face2 else 'first order (archived)'}]")
    hdr = (f"{'DX[mm]':>7} {'DT[s]':>9} {'Dc':>8} {'nr':>4} {'nz':>4} "
           f"{'u_lu':>7} {'a_lu':>7} {'d(rho)':>8} {'uzIn':>7} {'uzOut':>7} "
           f"{'|v|max':>9} {'TFmin':>10} "
           f"{'est[min]':>9}  verdict")
    print(hdr)
    print("-" * (len(hdr) + 12))
    for dx, dt, dc, u_in, label in candidates:
        r = floor_for(dx, dt, dc, args.seconds, u=u_in, face2=args.face2)
        steps = 3400.0 / dt
        est = steps / 150.0 / 60.0
        if not r["ok"]:
            print(f"{dx*1e3:7.2f} {dt:9.1e} {dc:8.2g} {'-':>4} {'-':>4} "
                  f"{'-':>7} {'-':>7} {'-':>8} {'-':>7} {'-':>7} "
                  f"{'-':>9} {'-':>10} {est:9.0f}  "
                  f"FAIL: {r['why']}   [{label}]")
            continue
        exact = abs(r["tf_min"] - 300.0) < 1e-3
        print(f"{dx*1e3:7.2f} {dt:9.1e} {dc:8.2g} {r['nr']:4d} {r['nz']:4d} "
              f"{r['u_lu']:7.4f} {r['alpha_lu']:7.4f} {r['d_rho']:8.4f} "
              f"{r['uz_min_face']:7.4f} {r['uz_out_face']:7.4f} "
              f"{r['vmax']:9.5f} {r['tf_min']:10.4f} {est:9.0f}  "
              f"{'PASS' if exact else 'DRIFT'}  [{label}]")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
