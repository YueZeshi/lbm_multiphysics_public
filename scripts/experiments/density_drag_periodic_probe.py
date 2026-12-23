"""Density pile-up under strong Darcy drag: 2D vs AX, periodic-box A/B.

Question (user, 2026-11-07): "when the moving-boundary / porous drag is strong,
our density gets pulled up by many times out of nowhere; the porous medium adds
no momentum, yet the drag pressure drop seems to pile density up. Is this an AX
format bug, or an intrinsic weakly-compressible-LBM Darcy effect that 2D shares?"

This instrument isolates the FORMAT from the BOUNDARY:

  * all-periodic box, uniform porosity, uniform body drive g, no open faces,
    no walls in the 2D leg (AX keeps its axis + no-slip radial wall pair).
    => no inlet/outlet mass book can contaminate the reading.
  * sweeping the dimensionless drag rate beta = eps * nu_lu * Dc_lu, which is
    the ONE self-variable shared by all three formats (2D explicit Guo force,
    AX strict Rong2010 Eq.(9) implicit drag).
  * readout: ring-weighted mass M(n) = sum_i r_i * mean_j rho_ij / sum_i r_i,
    rho min/max, ring-weighted axial velocity and mass flux, sampled at a fixed
    step ladder. A physical weakly-compressible density change is O(3 Ma^2),
    i.e. < 1e-2 here; anything O(1) that GROWS with step count is a mass-source
    defect, not a compressibility effect.

Usage (one leg per process is the safest on this Taichi/Win64 box):
    .venv/Scripts/python.exe scripts/experiments/density_drag_periodic_probe.py \
        --fmt ax --beta 0.2 --lane default --steps 4000
    .venv/Scripts/python.exe scripts/experiments/density_drag_periodic_probe.py \
        --fmt 2d --beta 0.2 --lane default --steps 4000
    ... --all                 # built-in ladder, one process, JSONL to stdout

All output is ASCII (Windows GBK console).
"""
from __future__ import annotations

import argparse
import json
import math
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

from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)

NU_LU = 0.2
EPS = 0.8
ACCEL = 2.0e-5        # AX body acceleration (LU); 2D uses eps*ACCEL for the same fixed point
NR = 12               # AX radial rows / 2D transverse rows
NZ = 8                # AX axial cells / 2D streamwise cells
CS2 = 1.0 / 3.0
BETAS = (0.0, 0.02, 0.05, 0.2, 0.5, 1.0, 1.5)
LANES = {
    # label: (drag_seed_compensation, darcy_exact_integrator, porous_eq_superficial)
    "default": (False, False, False),
    "darcy-high": (True, True, False),
    "superficial": (False, False, True),
    "dh+superficial": (True, True, True),
}
SAMPLE_STEPS = (0, 100, 300, 1000, 2000, 4000, 8000)


def build_ax(beta: float, lane: str):
    from LBM.LBM_ax import LBM2DAxialSolver

    seed, expint, superficial = LANES[lane]
    dc = beta / (EPS * NU_LU)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isPoro=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = NU_LU
    s.ext_f[None] = ti.Vector([0.0, ACCEL, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.drho.fill(0.0)
    s.solid.fill(1.0 - EPS)
    s.coefDarcy.fill(dc)
    s.coefForchheimer.fill(0.0)
    if expint:
        s.set_drag_exact_integrator(True)
    if seed:
        s.set_drag_seed_compensation(True)
    if superficial:
        s.set_porous_eq_superficial(True)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def build_2d(beta: float, lane: str):
    from LBM.LBM2D import LBM2DSolver

    dc = beta / (EPS * NU_LU)
    s = LBM2DSolver(
        NR, NZ, 1, 1, 1, "rho_drift_2d", False, False, True, False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    for face in range(4):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_viscosity(NU_LU)
    mask = np.ones((NR, NZ), dtype=np.float32)[..., None]
    s.set_poro_Darcy(mask, dc)
    # 2D body force is NOT multiplied by eps, so match AX's eps*g fixed point.
    s.ext_f[None] = [EPS * ACCEL, 0.0, 0.0]
    s.init_simulation()
    s.solid.fill(1.0 - EPS)
    s.init_simulation()
    return s


def read_ax(s):
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    r = (np.arange(rho.shape[0], dtype=np.float64) + 0.5)
    w = r[:, None]
    mass = float((w * rho).sum() / (w.sum() * rho.shape[1]))
    u_bulk = float((w * v[:, :, 1]).sum() / (w.sum() * rho.shape[1]))
    flux = float((w * rho * v[:, :, 1]).sum() / (w.sum() * rho.shape[1]))
    return {
        "mass": mass, "rho_min": float(rho.min()), "rho_max": float(rho.max()),
        "u_bulk": u_bulk, "flux": flux,
        "finite": bool(np.isfinite(rho).all() and np.isfinite(v).all()),
    }


def read_2d(s):
    rho = s.rho.to_numpy().reshape(NR, NZ)
    v = s.v.to_numpy().reshape(NR, NZ, 3)
    return {
        "mass": float(rho.mean()), "rho_min": float(rho.min()),
        "rho_max": float(rho.max()), "u_bulk": float(v[..., 0].mean()),
        "flux": float((rho * v[..., 0]).mean()),
        "finite": bool(np.isfinite(rho).all() and np.isfinite(v).all()),
    }


def run_leg(fmt: str, beta: float, lane: str, steps: int) -> dict:
    s = build_ax(beta, lane) if fmt == "ax" else build_2d(beta, lane)
    read = read_ax if fmt == "ax" else read_2d
    samples = []
    ladder = [x for x in SAMPLE_STEPS if x <= steps]
    if not ladder or ladder[-1] != steps:
        ladder.append(steps)
    for n in range(steps + 1):
        if n in ladder:
            row = read(s)
            row["step"] = n
            samples.append(row)
            if not row["finite"]:
                break
        if n < steps:
            s.step()
    dc = beta / (EPS * NU_LU)
    # Darcy fixed point (LU): u = eps*g/beta for both legs (2D drive = eps*g).
    u_darcy = (EPS * ACCEL / beta) if beta > 0 else math.inf
    return {
        "fmt": fmt, "beta": float(beta), "dc_lu": float(dc), "lane": lane,
        "steps": steps, "u_darcy": u_darcy,
        "ma2_drho_over_rho": (3.0 * (EPS * ACCEL / beta) ** 2 if beta > 0 else 0.0),
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", choices=("ax", "2d"), default="ax")
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--lane", choices=tuple(LANES), default="default")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    legs = []
    if args.all:
        for fmt in ("ax", "2d"):
            for beta in BETAS:
                lanes = tuple(LANES) if fmt == "ax" else ("default",)
                for lane in lanes:
                    legs.append((fmt, beta, lane))
    else:
        legs.append((args.fmt, args.beta, args.lane))

    out = open(args.out, "w", encoding="utf-8") if args.out else None
    try:
        for fmt, beta, lane in legs:
            try:
                rec = run_leg(fmt, beta, lane, args.steps)
                line = json.dumps(rec, sort_keys=True)
                print("RHOLEG " + line, flush=True)
                if out:
                    out.write(line + "\n")
                    out.flush()
            except Exception as exc:  # one bad leg must not erase the others
                rec = {"fmt": fmt, "beta": beta, "lane": lane,
                       "error": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
                line = json.dumps(rec, sort_keys=True)
                print("RHOLEG " + line, flush=True)
                if out:
                    out.write(line + "\n")
                    out.flush()
    finally:
        if out:
            out.close()


if __name__ == "__main__":
    main()
