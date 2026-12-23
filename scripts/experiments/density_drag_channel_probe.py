"""Open-channel Darcy pressure drop: density pile-up, BCs and 2D vs AX.

Companion to density_drag_periodic_probe.py. There the box is periodic (NO
pressure drop) and isolates the FORMAT. Here we build the real thing: a
velocity inlet, a porous layer in the middle, an open outlet, on the SAME
config path the production cases use (SimulationRunner). This is where the
user's "density gets pulled up many times" lives.

Physics (exact for the code's own kernel, see jet_bed_darcy_ladder.py):

    beta = eps * nu_lu * Dc_lu,   Dc_lu = Dc * dx^2
    cs^2 d(rho)/dz = -beta * u_lu      ->      d(rho) = 3 * beta * u_lu * L_lu
    equivalently     d(rho) = 3 * dp / (rho_ref * u_ref^2),  u_ref = dx/dt

So a density rise across a Darcy layer is NOT mysterious and NOT AX-specific:
it is how a weakly compressible LBM carries a pressure drop. It becomes
"many times" when dt is too large (u_ref too small). The format question is
whether AX adds anything ON TOP of that analytic span, and whether the outlet
BC adds a secular (unbounded) mass drift.

Matrix: fmt {ax,2d} x Dc {0, 1e8, 1e9, 3e9, 1e10} x BC
        {outlet_pressure, outlet_convective}.
Readout: step ladder of ring/area weighted mass, rho min/max, upstream and
downstream centre-plane density, face flux ratio, u; plus the analytic d(rho).

Usage:
    .venv/Scripts/python.exe scripts/experiments/density_drag_channel_probe.py \
        --fmt ax --dc 1e9 --bc outlet_convective --steps 6000
    ... --all --out tests/docs/experiments/data/density_drag_channel_2026-11-07.jsonl
ASCII only (Windows GBK console).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

from LBM.run.runner import SimulationRunner  # noqa: E402

ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)

# Lattice: DX=0.1 mm, DT=20 us -> u_ref = 5 m/s, nu_lu = 0.03 (tau = 0.59).
DX = 1.0e-4
DT = 2.0e-5
NU_PHYS = 1.5e-5
U_PHYS = 0.1
R_TUBE = 0.002          # 2 mm radius -> nr = 20
LZ = 0.010              # 10 mm long -> nz = 100
EPS = 0.8
LAYER_LO, LAYER_HI = 0.0025, 0.0075     # 5 mm porous slab
NU_LU = NU_PHYS * DT / DX ** 2
U_LU = U_PHYS * DT / DX
U_REF = DX / DT
CS2 = 1.0 / 3.0
DCS = (0.0, 1.0e8, 1.0e9, 3.0e9, 1.0e10)
BCS = ("outlet_pressure", "outlet_convective")
SAMPLE_STEPS = (0, 200, 500, 1000, 2000, 4000, 6000, 10000)


def beta_of(dc: float) -> float:
    return EPS * NU_LU * dc * DX ** 2


def analytic_drho(dc: float) -> float:
    """3 * beta * u_lu * L_lu over the porous slab."""
    return 3.0 * beta_of(dc) * U_LU * ((LAYER_HI - LAYER_LO) / DX)


def make_cfg(fmt: str, bc: str, inlet_rho: float | None = None,
             lane: str = "bare", conserve: bool = False) -> dict:
    axisym = fmt == "ax"
    basic = {"units": "si", "name": "rho_drag_channel", "dimension": 2,
             "axisym": axisym, "arch": "cpu", "type": "configuration",
             "collision": "bgk", "streaming": "ab"}
    if axisym and lane == "darcy-high":
        # the production A22 lane: derived drag velocity + exact integrator +
        # wall mass projection. Measured in the periodic probe to remove the
        # beta-dependent radial density artefact completely.
        basic.update({"dragSeedCompensation": True,
                      "darcyExactIntegrator": True,
                      "wallMassProjection": True})
    if axisym and conserve:
        basic["outletConvectiveMassConserving"] = True
    cfg = {
        "basic": basic,
        "module": {"flow": True, "porous_media": True,
                   "temperature": False, "chemistry": False, "radiation": False},
        # AX: (Lr, Lz); 2D: (Lx, Ly) with x the streamwise direction.
        "spaceControl": {"geometry": [R_TUBE, LZ] if axisym else [LZ, 2.0 * R_TUBE],
                         "DX": DX},
        "timeControl": {"startTime": 0, "endTime": 1.0, "DT": DT},
        "flowProperties": {"eos": "incompressible",
                           "viscosity": {"type": "constant", "value": NU_PHYS}},
        "outputControl": {"vtk": {"interval": 1e8, "path": "vtk_rho_drag",
                                  "LOD": 1, "clear": False},
                          "log": {"interval": 1e8, "LOD": 1},
                          "snapshot": {"interval": 1e8, "path": "snap_rho_drag.yaml"}},
        "initialCondition": {"flow": {"rho": 1.0, "velocity": [0.0, 0.0, 0.0]}},
    }
    inlet_ax = {"type": "inlet", "velocity": [0.0, U_PHYS]}
    inlet_2d = {"type": "inlet", "velocity": [U_PHYS, 0.0]}
    if inlet_rho is not None:
        inlet_ax["rho"] = inlet_rho
        inlet_2d["rho"] = inlet_rho
    if axisym:
        cfg["boundaryCondition"] = {
            "left": {"flow": {"type": "symmetric"}},
            "right": {"flow": {"type": "wall"}},
            "down": {"flow": inlet_ax},
            "up": {"flow": {"type": bc, "rho": 1.0}},
        }
    else:
        cfg["boundaryCondition"] = {
            "left": {"flow": inlet_2d},
            "right": {"flow": {"type": bc, "rho": 1.0}},
            "down": {"flow": {"type": "symmetric"}},
            "up": {"flow": {"type": "symmetric"}},
        }
    outlet_face = "up" if axisym else "right"
    if bc == "outlet_convective":
        # convective has no pressure anchor; the loader must not seed one
        cfg["boundaryCondition"][outlet_face]["flow"].pop("rho", None)
    # The porous slab is stamped BY INDEX in build(), not through a geometry
    # zone: the 2D/AX zone coordinate conventions differ, and an off-by-one
    # there would masquerade as a physics difference.
    return cfg


def build(fmt: str, dc: float, bc: str, inlet_rho: float | None = None,
          lane: str = "bare", conserve: bool = False):
    cfg = make_cfg(fmt, bc, inlet_rho, lane, conserve)
    log = logging.getLogger("rho_drag")
    log.addHandler(logging.NullHandler())
    r = SimulationRunner(cfg, log)
    # runner.run() normally sets this; probes that drive lb.step() themselves
    # must seed it before _load_all (load_time_and_output_control reads it).
    r.mode = "production"
    r._load_all(False)
    r._load_initial(None)
    lb = r.lb
    # Stamp the slab directly in LU. coefDarcy_lu = Dc_SI * dx^2 (the same
    # conversion set_poro_Darcy applies), so beta = eps*nu_lu*coef_lu.
    solid = np.zeros(lb.solid.shape, dtype=np.float32)
    coef = np.zeros(lb.coefDarcy.shape, dtype=np.float32)
    j0, j1 = int(LAYER_LO / DX), int(LAYER_HI / DX)
    dc_lu = dc * DX ** 2
    if fmt == "ax":
        solid[:, j0:j1] = 1.0 - EPS
        coef[:, j0:j1] = dc_lu
    else:
        solid[j0:j1, ...] = 1.0 - EPS
        coef[j0:j1, ...] = dc_lu
    lb.solid.from_numpy(solid)
    lb.coefDarcy.from_numpy(coef)
    if fmt != "ax":
        # LBM2D's darcy_force dispatches on poro_model (default SPHERICAL).
        # Writing coefDarcy alone leaves the Ergun branch active, which would
        # silently run the "2D control" with the WRONG drag law.
        from LBM.util.flag import PORO_MODEL
        lb.poro_model = PORO_MODEL.DARCY
    lb.init_simulation()
    return lb


def read(lb, fmt: str):
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    while rho.ndim > 2 and rho.shape[-1] == 1:
        rho = rho[..., 0]
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    # AX v is (nr, nz, 3) with z in slot 1; 2D v is (nx, ny, 1, 3) with x in
    # slot 0. Squeeze the singleton lattice axis before indexing the component.
    u_stream = np.asarray(v[..., 1] if fmt == "ax" else v[..., 0],
                          dtype=np.float64).squeeze()
    if fmt == "ax":
        r = (np.arange(rho.shape[0], dtype=np.float64) + 0.5)[:, None]
        mass = float((r * rho).sum() / (r.sum() * rho.shape[1]))
        prof = (r * rho).sum(axis=0) / r.sum()      # z profile, ring weighted
        u_bulk = float((r * u_stream).sum() / (r.sum() * rho.shape[1]))
        flux = float((r * rho * u_stream).sum() / (r.sum() * rho.shape[1]))
    else:
        mass = float(rho.mean())
        prof = rho.mean(axis=1)                      # x profile
        u_bulk = float(u_stream.mean())
        flux = float((rho * u_stream).mean())
    j0 = max(1, int(LAYER_LO / DX) - 4)
    j1 = min(len(prof) - 2, int(LAYER_HI / DX) + 4)
    return {
        "mass": mass, "rho_min": float(rho.min()), "rho_max": float(rho.max()),
        "rho_up": float(np.mean(prof[:max(2, j0 - 2)])),
        "rho_down": float(np.mean(prof[min(len(prof) - 2, j1 + 2):])),
        "rho_span": float(prof.max() - prof.min()),
        "u_bulk": u_bulk, "flux": flux,
        "finite": bool(np.isfinite(rho).all() and np.isfinite(v).all()),
    }


def run_leg(fmt: str, dc: float, bc: str, steps: int,
            inlet_rho: float | None = None, lane: str = "bare",
            conserve: bool = False) -> dict:
    lb = build(fmt, dc, bc, inlet_rho, lane, conserve)
    samples = []
    ladder = [x for x in SAMPLE_STEPS if x <= steps]
    if not ladder or ladder[-1] != steps:
        ladder.append(steps)
    for n in range(steps + 1):
        if n in ladder:
            row = read(lb, fmt)
            row["step"] = n
            samples.append(row)
            if not row["finite"]:
                break
        if n < steps:
            lb.step()
    return {
        "fmt": fmt, "dc": float(dc), "bc": bc, "steps": steps,
        "beta": beta_of(dc), "u_lu": U_LU, "u_ref": U_REF,
        "analytic_drho": analytic_drho(dc),
        "dp_pa": analytic_drho(dc) * U_REF ** 2 * CS2,
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", choices=("ax", "2d"), default="ax")
    ap.add_argument("--dc", type=float, default=1.0e9)
    ap.add_argument("--bc", choices=BCS, default="outlet_convective")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--inlet-rho", type=float, default=0.0,
                    help="0 = do not pin inlet density (Zou-He extrapolation)")
    ap.add_argument("--lane", choices=("bare", "darcy-high"), default="bare")
    ap.add_argument("--conserve", action="store_true",
                    help="arm basic.outletConvectiveMassConserving (ax only)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    irho = args.inlet_rho if args.inlet_rho > 0 else None
    legs = [(f, d, b) for f in ("ax", "2d") for d in DCS for b in BCS] if args.all else [
        (args.fmt, args.dc, args.bc)]
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    try:
        for fmt, dc, bc in legs:
            try:
                rec = run_leg(fmt, dc, bc, args.steps, irho, args.lane,
                              args.conserve)
                rec["inlet_rho"] = irho
                rec["lane"] = args.lane
                rec["conserve"] = args.conserve
                line = json.dumps(rec, sort_keys=True)
                print("CHANLEG " + line, flush=True)
            except Exception as exc:
                rec = {"fmt": fmt, "dc": dc, "bc": bc, "inlet_rho": irho,
                       "error": "%s: %s" % (type(exc).__name__, str(exc)[:400])}
                line = json.dumps(rec, sort_keys=True)
                print("CHANLEG " + line, flush=True)
            if out:
                out.write(line + "\n")
                out.flush()
    finally:
        if out:
            out.close()


if __name__ == "__main__":
    main()
