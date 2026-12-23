"""Evidence probe: is the ax legacy-AA scalar path conservative / closure-aware?

Runs the same species fixture under AB and legacy AA and reports
  * uniform-field deviation (the axis-closure litmus),
  * closed-box ΣH drift (exact conservation litmus),
for stream mode 20 (per-link cylindrical closure; the only behaviour).

Usage:
    .venv/Scripts/python.exe scripts/probe_ax_aa_scalar_legacy.py [steps] [nr] [nz]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import taichi as ti  # noqa: E402

from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402


def _solver(streaming, mode, nr, nz, uniform, diff=0.02, dx=1.0, dt=1.0):
    from LBM.LBM_ax import LBM2DAxialSolver

    s = LBM2DAxialSolver(
        Lx=float(nr) * dx, Ly=float(nz) * dt, nz=nz, dx=dx, dt=dt,
        isChemical=True, streaming_model=streaming, collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 0
    s.set_viscosity(0.02)
    s.set_specie("N2", False, 28.0)
    s.set_specie("A", False, 100.0)
    s.set_inert_specie("N2")
    s.set_specie_diff("N2", diff)
    s.set_specie_diff("A", diff)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs([BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall])
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    s.init_specie("N2", 1.0)
    blob = np.full((s.nr, s.nz), 0.3 if uniform else 0.0)
    if not uniform:
        for i in range(s.nr):
            for j in range(s.nz):
                blob[i, j] = 0.5 * np.exp(-(((i - s.nr / 2) / 2.0) ** 2
                                            + ((j - s.nz / 2) / 2.0) ** 2))
    s.init_specie("A", blob)
    s.init_simulation()
    return s


def _mass(s):
    return sum(float(s.sp_g_comp[k][q].to_numpy().sum())
               for k in range(len(s.sp_g_comp)) for q in range(5))


def run(streaming, mode, steps, nr=16, nz=8):
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = _solver(streaming, mode, nr, nz, uniform=True)
    r = np.array([s.r_field[i] for i in range(s.nr)])
    m0 = _mass(s)
    for _ in range(steps):
        s.step()
    phi = (sum(s.sp_g_comp[1][q].to_numpy() for q in range(5)) / r[:, None])
    uni_dev = float(np.abs(phi - 0.3).max())
    uni_drift = abs(_mass(s) / m0 - 1.0)

    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s2 = _solver(streaming, mode, nr, nz, uniform=False)
    m0b = _mass(s2)
    for _ in range(steps):
        s2.step()
    blob_drift = abs(_mass(s2) / m0b - 1.0)
    return uni_dev, uni_drift, blob_drift


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    nr = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    nz = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    print(f"steps={steps} grid={nr}x{nz}  (f32; the per-link closure is the only behaviour)")
    print(f"{'stream':>6} {'mode':>5} {'uniform maxdev':>16} {'uniform drift':>14} "
          f"{'blob drift':>12}")
    for sm, nm in ((STREAMING_MODEL.AB, "AB"), (STREAMING_MODEL.AA, "AA")):
        for mode in (20,):
            try:
                d, du, db = run(sm, mode, steps, nr, nz)
                print(f"{nm:>6} {mode:>5} {d:16.3e} {du:14.3e} {db:12.3e}")
            except Exception as exc:                                    # noqa: BLE001
                print(f"{nm:>6} {mode:>5} FAILED {type(exc).__name__}: {exc}")
