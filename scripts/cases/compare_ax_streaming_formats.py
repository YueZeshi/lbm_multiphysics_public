"""AB vs AA two-format comparison on identical setups (strict axisymmetric format).

The two streaming variants share the collision, source terms, wall formulas and
the whole scalar pipeline; they differ only in how the single/double lattice is
organised (AA: one lattice, in-place phases; AB: two lattices, explicit stream +
swap).  Theoretically they should reproduce the SAME discrete trajectory.

Reported per case: max / RMS difference of the flow and scalar fields, plus the
integral quantities (conversion, TS center) for the coupled case.

Usage: .venv/Scripts/python.exe scripts/compare_ax_streaming_formats.py
"""
from __future__ import annotations

import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import taichi as ti  # noqa: E402

from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402


def _rel(a, b):
    """(max abs diff, rms diff, max |reference|)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.abs(d).max()), float(np.sqrt((d ** 2).mean())), float(np.abs(b).max())


def _quiescent(streaming, steps=200, nr=33, nz=32, mode=20):
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    from LBM.LBM_ax import LBM2DAxialSolver

    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         isThermal=True, streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for f in range(4):
        s.set_TF_BC(f, BC.zeroGradient)
        s.set_TS_BC(f, BC.zeroGradient)
    s.set_fluid_thermal_diff(0.02)
    s.set_solid_thermal_diff(0.02)
    s.set_viscosity(0.05)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.TF_S.fill(0.35)
    s.TS_S.fill(0.35)
    s.init_simulation()
    for _ in range(steps):
        s.step()
    return s


def _driven(streaming, steps=4000, nr=24, nz=16, force=2e-6, mode=20, tau=0.8):
    """Force-driven pipe using the canonical strict-format init pattern.

    (see tests/axisym/strict/test_guo2009_taichi_production.py: set visco,
    ext_f, rho/v; init_flow_strict; t=1 to skip reseeding —
    then seed the scalar populations explicitly).
    """
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    from LBM.LBM_ax import LBM2DAxialSolver

    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         isThermal=True, streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for f in range(4):
        s.set_TF_BC(f, BC.zeroGradient)
        s.set_TS_BC(f, BC.zeroGradient)
    s.set_fluid_thermal_diff(0.02)
    s.set_solid_thermal_diff(0.02)
    s.visco = tau / 3.0
    s.solid.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, force, 0.0])
    s.rho.fill(1.0)
    s.v_raw.fill(0.0)
    s.v.fill(0.0)
    s.TF_S.fill(0.35)
    s.TS_S.fill(0.35)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)                      # skip the public first-step reseed
    s.scalar.init_scalar_g_from_S()
    s.scalar.copy_scalar_g_to_G()
    for _ in range(steps):
        s.step()
    return s


def _coupled(streaming, steps=10000, config="configs/thick_particle_ax_dt5e4.yaml"):
    """Full multiphysics case through the production config path."""
    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    with open(config, encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = "cpu"
    cfg["basic"]["streaming"] = streaming.name.lower()
    cfg["module"]["radiation"] = False
    logger = logging.getLogger("cmp")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    # the strict format must be selected BEFORE the initial state is built
    runner._load_initial()
    lb.init_simulation()
    for _ in range(steps):
        lb.step()
    return lb


def main():
    print("== case A: quiescent, adiabatic walls, uniform TF/TS (strict format, mode 20) ==")
    a = _quiescent(STREAMING_MODEL.AB)
    ab = (a.v.to_numpy().copy(), a.TF_S.to_numpy().copy(), a.TS_S.to_numpy().copy(),
          a.rho.to_numpy().copy())
    b = _quiescent(STREAMING_MODEL.AA)
    aa = (b.v.to_numpy().copy(), b.TF_S.to_numpy().copy(), b.TS_S.to_numpy().copy(),
          b.rho.to_numpy().copy())
    for name, x, y in zip(("u", "TF", "TS", "rho"), ab, aa):
        mx, rms, ref = _rel(x, y)
        print(f"  {name:4s} max|AB-AA|={mx:.3e}  rms={rms:.3e}  (|ref|max={ref:.3e})")

    print("\n== case B: force-driven pipe, 4000 steps (steady Poiseuille) ==")
    a = _driven(STREAMING_MODEL.AB)
    # snapshot BEFORE ti.reset() invalidates the first solver's fields
    ab = dict(v=a.v.to_numpy().copy(), rho=a.rho.to_numpy().copy(),
              TF=a.TF_S.to_numpy().copy())
    b = _driven(STREAMING_MODEL.AA)
    aa = dict(v=b.v.to_numpy().copy(), rho=b.rho.to_numpy().copy(),
              TF=b.TF_S.to_numpy().copy())
    for name in ("v", "rho", "TF"):
        mx, rms, ref = _rel(ab[name], aa[name])
        rel = mx / ref if ref else float("nan")
        print(f"  {name:4s} max|AB-AA|={mx:.3e}  rms={rms:.3e}  rel_to_ref={rel:.3e}")
    uz_ab = ab["v"][:, 1:-1, 1].mean(axis=1)
    uz_aa = aa["v"][:, 1:-1, 1].mean(axis=1)
    print(f"  u_z(r) profile: max|AB-AA|={np.abs(uz_ab - uz_aa).max():.3e} "
          f"u_max_AB={uz_ab.max():.6e}  rel={np.abs(uz_ab - uz_aa).max() / uz_ab.max():.3e}")

    print("\n== case C: thick_particle_ax (DT=5e-4), 10000 steps = 5 s, strict format ==")
    a = _coupled(STREAMING_MODEL.AB)
    ab = dict(v=a.v.to_numpy().copy(), rho=a.rho.to_numpy().copy(),
              TF=a.TF_S.to_numpy().copy(), TS=a.TS_S.to_numpy().copy(),
              wood=a.sp_FIX_S[0].to_numpy().copy(),
              ts_c=float(a.TS_S.to_numpy()[0, a.nz // 2]) * a.TS_v_scale + a.TS_v_ref)
    b = _coupled(STREAMING_MODEL.AA)
    aa = dict(v=b.v.to_numpy().copy(), rho=b.rho.to_numpy().copy(),
              TF=b.TF_S.to_numpy().copy(), TS=b.TS_S.to_numpy().copy(),
              wood=b.sp_FIX_S[0].to_numpy().copy(),
              ts_c=float(b.TS_S.to_numpy()[0, b.nz // 2]) * b.TS_v_scale + b.TS_v_ref)
    for name in ("v", "rho", "TF", "TS", "wood"):
        mx, rms, ref = _rel(ab[name], aa[name])
        print(f"  {name:4s} max|AB-AA|={mx:.3e}  rms={rms:.3e}  (|ref|max={ref:.3e})")
    print(f"  TS center: AB={ab['ts_c']:.3f} K  AA={aa['ts_c']:.3f} K  "
          f"delta={abs(ab['ts_c'] - aa['ts_c']):.3f} K")


if __name__ == "__main__":
    main()
