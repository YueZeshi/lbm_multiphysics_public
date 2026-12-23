"""LBM2D lattice-scale invariance floor probe .

Why this exists
---------------
The 3D audit (report `` SS28.6) added an
amplitude-class unit-chain gate, `test_validation_poiseuille_3d.py::
test_lattice_scale_invariance`: the *same dimensionless* Poiseuille problem
(same cell counts, same nu_lu, same F_lu) run on two unit legs (dx=1 vs
dx!=1) must give pointwise identical profiles. LBM2D had no such gate -- its
Poiseuille module only checks normalised shape R^2, an absolute wall value and
the AA-vs-AB deviation, i.e. it is blind to a missing/extra dx factor in the
`set_viscosity` phys->LU chain or in the geometry/wall-distance terms.

Before writing a tolerance we measure the floor (AGENTS discipline A10: a
conservation/parity gate must sit *above* the quantisation floor of its own
difference). The discriminator is the one ax learned (`ax_force_lattice_scale
_probe.py`, AGENTS "body force DX!=1" entry):

  * a genuine unit-chain leak varies **continuously** with dx;
  * f32 representation error appears **only on "dirty" dx** (2e-4, 5e-4 are not
    exactly representable) and stays at ulp level on clean dx (1, 2, 2**-n),
    because `nu_lu = nu_phys*dt/dx**2` and the lattice spacing itself round off.

So we run clean legs and dirty legs and compare both against the dx=1 leg.

Usage (repo .venv python, serialized -- one process per fp mode):
    .venv/Scripts/python.exe scripts/experiments/lbm2d_lattice_scale_invariance_probe.py f64
    .venv/Scripts/python.exe scripts/experiments/lbm2d_lattice_scale_invariance_probe.py f32

Output is ASCII only (Windows console is GBK).
"""
from __future__ import annotations

import sys

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

# ── Dimensionless work point (identical on every unit leg) ──────────────
NX, NY = 40, 20
NU_LU = 0.1                 # tau = 3*nu + 0.5 = 0.8, omega = 1.25
F_LU = 1e-4                 # ext_f is read raw in lattice units
H_CELLS = NY - 1            # on-grid walls (AGENTS convention)
U_MAX_LU = F_LU * H_CELLS**2 / (8.0 * NU_LU)   # continuum theory
STEPS = 2000

# (label, dx, dt, clean-representable?)
LEGS = [
    ("dx=1  dt=1   clean", 1.0, 1.0),
    ("dx=2  dt=2   clean", 2.0, 2.0),
    ("dx=1/2 dt=1/2 clean", 0.5, 0.5),
    ("dx=2e-4 dt=5e-5 dirty", 2e-4, 5e-5),
    ("dx=5e-4 dt=1e-3 dirty", 5e-4, 1e-3),
]


def run_leg(fp: str, col: COLLISION_MODEL, dx: float, dt: float,
            steps: int = STEPS):
    """One 2D Poiseuille leg on the same dimensionless problem, unit-scaled."""
    ti.init(arch=ti.cpu, default_fp=ti.f64 if fp == "f64" else ti.f32)
    s = LBM2DSolver(
        NX * dx, NY * dx, 1, dx, dt,
        f"inv_{col.name}_{dx:g}",
        False, False, False, False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=col,
    )
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    # nu_phys chosen so that nu_phys*dt/dx**2 == NU_LU exactly on this leg.
    s.set_viscosity(NU_LU * dx * dx / dt)
    if col == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
    s.ext_f[None] = ti.Vector([F_LU, 0.0, 0.0])
    s.init_simulation()
    for _ in range(steps):
        s.step()
    u = s.v.to_numpy()[..., 0, :]          # (NX, NY, 3) -- 2D fields carry a trailing Z=1
    if np.any(~np.isfinite(u)):
        raise RuntimeError(f"non-finite velocity, fp={fp} col={col.name} dx={dx}")
    nu_lu = float(s.visco[None])
    field = np.asarray(u, dtype=np.float64)          # (NX, NY, 3)
    return field, np.asarray(u[NX // 2, :, 0], dtype=np.float64), nu_lu


def report(fp: str, steps: int = STEPS) -> None:
    print(f"\n=== fp={fp}  grid={NX}x{NY}  nu_lu={NU_LU}  F_lu={F_LU}  steps={steps}")
    print(f"    theory u_max = {U_MAX_LU:.8f} LU")
    for col in (COLLISION_MODEL.BGK, COLLISION_MODEL.MRT):
        ref = None
        ref_field = None
        print(f"\n--- {col.name} / AB / periodic-x, wall-y")
        for label, dx, dt in LEGS:
            field, prof, nu_lu = run_leg(fp, col, dx, dt, steps)
            u_max = float(np.max(np.abs(prof)))
            coef = np.polyfit(np.arange(len(prof), dtype=np.float64), prof, 2)
            nu_eff = -F_LU / (2.0 * coef[0])
            amp = u_max / U_MAX_LU - 1.0
            wall = max(abs(float(prof[0])), abs(float(prof[-1]))) / u_max
            if ref is None:
                ref, ref_field = prof, field
                rel = rel_full = 0.0
            else:
                rel = float(np.abs(prof - ref).max() / np.max(np.abs(ref)))
                rel_full = float(np.abs(field - ref_field).max()
                                 / np.max(np.abs(ref_field)))
            print(
                f"  {label:26s} nu_lu_readback={nu_lu:.12g}  "
                f"u_max/u_theory={amp:+.6%}  nu_eff/nu={nu_eff / NU_LU:.8f}  "
                f"wall/u_max={wall:.3e}  rel_centerline={rel:.3e}  "
                f"rel_full_field={rel_full:.3e}"
            )


if __name__ == "__main__":
    argv = sys.argv[1:]
    steps = STEPS
    if "--steps" in argv:
        i = argv.index("--steps")
        steps = int(argv[i + 1])
        del argv[i:i + 2]
    for mode in (argv or ["f64"]):
        if mode not in ("f32", "f64"):
            raise SystemExit(f"unknown fp mode {mode!r} (expected f32|f64)")
        report(mode, steps)
