"""Probe: gas/solid (solid==1) interface heat channel in 3D vs ax.

B1 of docs/audit/ax_vs_3d_pyrolysis_consistency_2026-11-18.md: in 3D the volumetric
exchange only runs for 0<solid<1, and a solid>=1 neighbour makes the TF populations
bounce back unchanged, so a hot solid wall never heats the gas next to it. ax has
apply_solid_interface_flux (h = 2*k_g/dx on every gas/solid>=1 face).

Cases (each in its own process, one Taichi runtime per process):

    --case 3d   hot solid slab (solid=1 plane) at TS=1200 K, gas at 300 K
    --case ax   the same in the axisymmetric solver

Reading: TF of the first gas cell off the wall after N steps, TS of the wall cell,
and the analytic per-step energy transfer  q = analytic_exchange_heat(dT, hA, dt, c_g, c_s).
"""
import argparse
import subprocess
import sys

import numpy as np
import taichi as ti

from LBM.util.flag import STREAMING_MODEL

DX = 1.0e-3
DT = 1.0e-3
T_WALL = 1200.0
T_GAS = 300.0
STEPS = 40
CP_G = 1100.0
CP_S = 1800.0
RHO_G = 0.8
RHO_S = 2600.0
K_G = 0.05


def _build_3d():
    from LBM.LBM3D import LBM3DSolver as Solver

    s = Solver(X=8 * DX, Y=8 * DX, Z=8 * DX, dx=DX, dt=DT, isThermal=True)
    s.set_solid_capacity(CP_S)
    s.rhos.fill(RHO_S)
    s.init_simulation()
    s.set_fluid_Trange([200.0, 2400.0])
    s.set_solid_Trange([200.0, 2400.0])
    solid = np.zeros((s.nx, s.ny, s.nz), dtype=np.float32)
    solid[0, :, :] = 1.0
    s.solid.from_numpy(solid)
    s.rho.fill(RHO_G)
    s.v.fill(ti.Vector([0.0, 0.0, 0.0]))
    s.TF.S.fill((T_GAS - s.TF.v_ref) / s.TF.v_scale)
    s.TS.S.fill((T_WALL - s.TS.v_ref) / s.TS.v_scale)
    return s


def _run_3d():
    s = _build_3d()
    def tf(i):
        return s.TF.v_ref + float(s.TF.S[i]) * s.TF.v_scale

    def ts(i):
        return s.TS.v_ref + float(s.TS.S[i]) * s.TS.v_scale
    i_wall = (0, 4, 4)
    i_gas = (1, 4, 4)
    i_far = (4, 4, 4)
    print(f"3d  solid==1 slab: wall TS={ts(i_wall):.3f} K, gas TF={tf(i_gas):.3f} K")
    for _ in range(STEPS):
        s.step()
    print(f"3d  after {STEPS} steps: wall TS={ts(i_wall):.3f} K, "
          f"gas TF={tf(i_gas):.3f} K, far gas TF={tf(i_far):.3f} K")


def _build_ax():
    from LBM.LBM_ax import LBM2DAxialSolver as Solver

    s = Solver(Lx=1.0, Ly=8 * DX, nz=8, dx=DX, dt=DT, isThermal=True,
               streaming_model=STREAMING_MODEL.AB)
    s.set_solid_capacity(CP_S)
    s.rhos.fill(RHO_S)
    s.solid.fill(0.0)
    s.rho.fill(RHO_G)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.init_simulation()
    s.set_fluid_Trange([200.0, 2400.0])
    s.set_solid_Trange([200.0, 2400.0])
    solid = np.zeros((s.nr, s.nz), dtype=np.float32)
    solid[0, :] = 1.0
    s.solid.from_numpy(solid)
    s.TF_S.fill((T_GAS - s.TF_v_ref) / s.TF_v_scale)
    s.TS_S.fill((T_WALL - s.TS_v_ref) / s.TS_v_scale)
    return s


def _run_ax():
    s = _build_ax()

    def tf(i, j):
        return s.TF_v_ref + s.TF_S[i, j] * s.TF_v_scale

    def ts(i, j):
        return s.TS_v_ref + s.TS_S[i, j] * s.TS_v_scale

    print(f"ax  solid==1 ring: wall TS={ts(0, 4):.3f} K, gas TF={tf(1, 4):.3f} K")
    for _ in range(STEPS):
        s.step()
    print(f"ax  after {STEPS} steps: wall TS={ts(0, 4):.3f} K, "
          f"gas TF={tf(1, 4):.3f} K, far gas TF={tf(4, 4):.3f} K")


CASES = {"3d": _run_3d, "ax": _run_ax}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES))
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)
    if args.all:
        for name in ("3d", "ax"):
            print(f"== {name} ==", flush=True)
            subprocess.run([sys.executable, __file__, "--case", name], check=False)
        return 0
    if not args.case:
        ap.error("give --case <name> or --all")
    ti.init(arch=ti.cpu)
    CASES[args.case]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
