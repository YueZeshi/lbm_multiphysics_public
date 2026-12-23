"""Darcy rung ladder S0 -> S2, simple to complex, at Ma = 0.02.

User instruction: "马赫数太大 你缩小一下dt然后重新仿真 从简到繁依次进行".

Measured beforehand (scripts/experiments/jet_bed_pressure_reach.py):
  * leg 1 as it stood ran Ma 0.088 and the BIOMASS layer's own analytic density
    error was d(rho) = 0.372 -- 37 % of the local density.  So "Mach too large"
    is not a hunch, it is 7x past the 0.05 threshold.
  * shrinking DT at FIXED DX is not the fix: nu_LU = nu DT / DX^2 falls with it
    and tau = 3 nu_LU + 0.5 goes 0.729 -> 0.523 -> 0.502, i.e. straight into the
    low-tau regime that already NaN'd at tau 0.538 on the axis-outlet corner.
  * holding nu_LU and shrinking BOTH: Ma 0.05 -> d(rho) 0.12, Ma 0.02 -> 0.019,
    Ma 0.01 -> 0.0048.  Ma 0.02 is the knee (2.7 min per rung here).

This script runs the rungs at Ma 0.02 (DX 0.1138 mm, DT 6.571e-5, nu_LU 0.0761,
tau 0.728) and checks each against the analytic Darcy balance read out of the
solver's OWN kernel:

    _flow.py  a *= eps ; beta = eps * _mu_lu(i,j) * coefDarcy(i,j) ; a -= beta*u
    _io.py    set_poro_Darcy:  coefDarcy *= self.dx**2
    =>  beta = eps * nu_LU * Dc * DX^2
    steady, developed, no inertia:    (1/rho) dp/dz = beta * u
    with cs_lu^2 = 1/3:               d(rho) = 3 * beta * u_lu * L_lu

Rungs:
    S0  empty tube                  -> flow must be uniform, d(rho) ~ 0
    S1  one biomass layer (5 mm)    -> d(rho) vs the analytic 0.0192
    S2  quartz | biomass | quartz   -> d(rho) vs the SUM of the three

The rungs use the RESCALED Dc leg 1 already carries (the physical one needs
DX ~ 10.7 um; see the reachability script).  What is being verified here is the
IMPLEMENTATION against its own model, at a compressibility error of 2 % rather
than 37 %.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

# ---------------------------------------------------------------- lattice
MA_TARGET = 0.02
CS_LU = 1.0 / 3.0 ** 0.5
NU_PHYS = 1.5e-5
NU_LU_TARGET = 0.0761
U_PHYS = 0.02
R_TUBE = 0.015

# ---------------------------------------------------------------- media
# Dc / 10 per the user's "darcy 可以都设置的小一点".  d(rho) = 3 beta u_lu L_lu
# is LINEAR in Dc, so this takes the S2 stack error from 0.082 to 0.008 at
# Ma 0.02 -- inside the 0.05 representability threshold without touching Ma.
# The 8.65x quartz:biomass ratio is preserved.
QF = dict(eps=0.95, Dc=3.7e5, name="quartz wool")
BIO = dict(eps=0.40, Dc=3.2e6, name="biomass")


def lattice() -> tuple[float, float]:
    u_lu = MA_TARGET * CS_LU
    dx = NU_PHYS * u_lu / (U_PHYS * NU_LU_TARGET)
    dt = dx * u_lu / U_PHYS
    return dx, dt


def beta_of(dx: float, dt: float, eps: float, dc: float) -> float:
    nu_lu = NU_PHYS * dt / dx**2
    return eps * nu_lu * dc * dx**2


def analytic_drho(dx: float, dt: float, medium: dict, thickness: float) -> float:
    u_lu = U_PHYS * dt / dx
    b = beta_of(dx, dt, medium["eps"], medium["Dc"])
    return 3.0 * b * u_lu * (thickness / dx)


def build(dx: float, dt: float, layers: list[tuple[float, float, dict]],
          lz: float):
    """layers = [(z_lo, z_hi, medium)]; the rest of the tube is empty."""
    from LBM.run.runner import SimulationRunner

    cfg = {
        "basic": {"units": "si", "name": "ladder", "dimension": 2,
                  "axisym": True, "arch": "cpu", "type": "configuration",
                  "collision": "bgk", "streaming": "ab"},
        "module": {"flow": True, "porous_media": bool(layers),
                   "temperature": False, "chemistry": False, "radiation": False},
        "spaceControl": {"geometry": [R_TUBE, lz], "DX": dx},
        "timeControl": {"startTime": 0, "endTime": 1.0, "DT": dt},
        "flowProperties": {"eos": "incompressible",
                           "viscosity": {"type": "constant", "value": NU_PHYS}},
        "boundaryCondition": {
            "left": {"flow": {"type": "symmetric"}},
            "right": {"flow": {"type": "wall"}},
            "down": {"flow": {"type": "inlet", "velocity": [0.0, U_PHYS]}},
            # OPEN (zero-gradient) outlet per the user.  `outlet` and
            # `outlet_pressure` are the SAME BC_FLOW value (2) so the rename is a
            # no-op; `outlet_convective` (6) is the distinct one -- _flow.py
            # copies rho AND u from the inboard neighbour and imposes no
            # pressure.  No `rho` key: there is no pressure to pin.
            "up": {"flow": {"type": "outlet_convective"}},
        },
        "outputControl": {"vtk": {"interval": 1e8, "path": "vtk_ladder",
                                  "LOD": 1, "clear": False},
                          "log": {"interval": 1e8, "LOD": 1},
                          "snapshot": {"interval": 1e8, "path": "snap.yaml"}},
        "initialCondition": {"flow": {"rho": 1.0, "velocity": [0.0, 0.0, 0.0]}},
    }
    if layers:
        geo, solid = {}, {}
        for k, (lo, hi, med) in enumerate(layers):
            zname = f"layer{k}"
            geo[zname] = {"type": "cylinder",
                          "center": [0.0, (lo + hi) / 2.0],
                          "radius": R_TUBE * 1.07,   # cover the built extent
                          "height": hi - lo}
            solid[zname] = {"zone": zname, "type": "poro", "rho": 600.0,
                            "porosity": med["eps"], "porousModel": "darcy-high",
                            "darcy": med["Dc"]}
        cfg["geometry"] = geo
        cfg["initialCondition"]["solid"] = solid

    log = logging.getLogger("ladder")
    log.addHandler(logging.NullHandler())
    r = SimulationRunner(cfg, log)
    r._load_all(False)
    r._load_initial(None)
    r.lb.init_simulation()
    return r.lb


def run_rung(label: str, layers, lz: float, steps: int, probes):
    dx, dt = lattice()
    lb = build(dx, dt, layers, lz)
    nz = lb.nz
    print(f"--- {label} ---")
    print(f"  DX={dx*1e3:.4f} mm  DT={dt:.4e} s  u_lu={U_PHYS*dt/dx:.5f}  "
          f"Ma={U_PHYS*dt/dx/CS_LU:.4f}  nr={lb.nr} nz={nz}  "
          f"steps={steps}")
    for n in range(1, steps + 1):
        lb.step()
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        if not np.all(np.isfinite(v)):
            ij = np.argwhere(~np.isfinite(v[:, :, 0]))
            print(f"  NON-FINITE at step {n}, first {ij[:4].tolist()}")
            return None
    rho = lb.rho.to_numpy()
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    # use the axis column (r = 0) and the mean over the mid-radius band
    out = {}
    for name, z in probes:
        j = int(round(z / dx))
        j = min(max(j, 0), nz - 1)
        out[name] = float(rho[:, j].mean())
    print(f"  |v|max={np.abs(v).max():.6f}  "
          f"u_z(axis, mid)={v[:, nz//2, 1].mean():.6f}  "
          f"rho span={rho.min():.6f}..{rho.max():.6f}")
    for name, val in out.items():
        print(f"    rho[{name:>10s}] = {val:.8f}")
    return out, dx, dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    args = ap.parse_args()
    dx, dt = lattice()
    print(f"lattice: DX={dx*1e3:.5f} mm  DT={dt:.5e} s  "
          f"nu_LU={NU_PHYS*dt/dx**2:.5f}  tau={3*NU_PHYS*dt/dx**2+0.5:.5f}  "
          f"Ma={U_PHYS*dt/dx/CS_LU:.4f}")
    print()

    # ---- S0: empty tube -------------------------------------------------
    LZ0 = 0.020
    r0 = run_rung("S0  empty tube, 20 mm (BC + uniformity baseline)", [],
                  LZ0, args.steps,
                  [("z=2mm", 0.002), ("z=10mm", 0.010), ("z=18mm", 0.018)])
    if r0:
        o, _, _ = r0
        print(f"  => S0 d(rho) along the tube = "
              f"{o['z=18mm'] - o['z=2mm']:+.2e} (expected ~0: no drag)")

    # ---- S1: one biomass layer -----------------------------------------
    LZ1 = 0.025
    base = 0.010          # 10 mm upstream
    bio_lo, bio_hi = base, base + 0.005
    r1 = run_rung("S1  one biomass layer 5 mm in a 25 mm tube",
                  [(bio_lo, bio_hi, BIO)], LZ1, args.steps,
                  [("before", base - 0.002), ("after", bio_hi + 0.002)])
    if r1:
        o, _, _ = r1
        meas = o["after"] - o["before"]
        pred = -analytic_drho(dx, dt, BIO, 0.005)
        print(f"  => S1 measured d(rho) = {meas:+.6f}   analytic = {pred:+.6f}"
              f"   ratio = {meas/pred:.4f}")

    # ---- S2: the real three-layer stack --------------------------------
    LZ2 = 0.085
    b0 = 0.010
    qf1 = (b0, b0 + 0.030)
    bio2 = (qf1[1], qf1[1] + 0.005)
    qf2 = (bio2[1], bio2[1] + 0.030)
    r2 = run_rung("S2  quartz 30 | biomass 5 | quartz 30 in an 85 mm tube",
                  [(qf1[0], qf1[1], QF), (bio2[0], bio2[1], BIO),
                   (qf2[0], qf2[1], QF)], LZ2, args.steps,
                  [("before", b0 - 0.002), ("after", qf2[1] + 0.002)])
    if r2:
        o, _, _ = r2
        meas = o["after"] - o["before"]
        pred = -(analytic_drho(dx, dt, QF, 0.030)
                 + analytic_drho(dx, dt, BIO, 0.005)
                 + analytic_drho(dx, dt, QF, 0.030))
        print(f"  => S2 measured d(rho) = {meas:+.6f}   analytic = {pred:+.6f}"
              f"   ratio = {meas/pred:.4f}")
        print(f"     (series sum: quartz {analytic_drho(dx,dt,QF,0.030):.6f}"
              f" x2 + biomass {analytic_drho(dx,dt,BIO,0.005):.6f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
