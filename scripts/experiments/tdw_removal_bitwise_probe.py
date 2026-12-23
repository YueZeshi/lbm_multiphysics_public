"""Bitwise A/B probe for the TDW removal (ax, default path).

WHY.  The ruling was "delete the ax TDW feature, keep the DEFAULT path bit for
bit".  The tree carries concurrent 3D work, so `git stash` / a second checkout
is not available.  This probe is the executable gate: it runs one fixed ax
thermal + mass-source + pressure-ledger leg for 200 steps and prints SHA-256
hashes of every field the step touches (density, velocity, populations, fluid
temperature, the absolute-pressure / real-gas-density ledger).  The same
command is run immediately BEFORE and AFTER the edit in the same working tree;
equal hashes prove the default arithmetic did not move.

The leg is deliberately temperature-NON-uniform and pressureEvolution-armed:
that exercises `_geq` / `_source` / the pyro injector / the macro recovery --
the exact call sites whose `theta` argument is dropped -- at theta == 1, i.e.
the only book the retired feature ever had on the default path.

Usage:
    .venv/Scripts/python.exe scripts/experiments/tdw_removal_bitwise_probe.py [--steps 200]
"""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 12, 8
DX = DT = 1.0
P0 = 101325.0
R_GAS = 297.0
T_REF = 300.0
T_SCALE = 1700.0


def _build_solver():
    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=DX, dt=DT,
        isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.init_field(s.TF_S, 0.0)
    s.init_field(s.TS_S, 0.0)
    return s


def _seed(s):
    """Non-uniform density / temperature / velocity: every theta call site live."""
    r = (np.arange(NR, dtype=np.float64) + 0.5) * DX
    z = (np.arange(NZ, dtype=np.float64) + 0.5) * DX
    R, L = r[-1], z[-1]

    rho = 1.0 + 1.0e-3 * np.cos(np.pi * r / R)[:, None] * np.cos(np.pi * z / L)[None, :]
    s.rho.from_numpy(rho.astype(np.float32))

    u = np.zeros((NR, NZ, 3), dtype=np.float32)
    u[:, :, 0] = 1.0e-2 * np.outer(np.sin(np.pi * r / R), np.cos(np.pi * z / L))
    u[:, :, 1] = 2.0e-2 * np.outer(np.cos(np.pi * r / (2.0 * R)), np.sin(np.pi * z / L))
    s.v.from_numpy(u)
    s.v_raw.from_numpy(u)

    # Normalized T field: 0 .. 1 over the band, i.e. 300 .. 2000 K.
    tf = 0.5 * (1.0 + np.cos(np.pi * r / R))[:, None] * np.ones((1, NZ))
    tf_field = s.TF_S
    for i in range(NR):
        for j in range(NZ):
            tf_field[i, j] = float(tf[i, j])
    return s


def _hash(s):
    h = hashlib.sha256()
    for name, field in (
        ("rho", s.rho),
        ("v", s.v),
        ("G", s.G_buffer),
        ("TF_S", s.TF_S),
        ("p_abs", s._p_abs),
        ("p_rho_g", s._p_rho_g),
    ):
        arr = np.ascontiguousarray(field.to_numpy())
        h.update(name.encode("ascii"))
        h.update(str(arr.shape).encode("ascii"))
        h.update(arr.astype(np.float64).tobytes())
        print(f"  {name:8s} shape={arr.shape} sum={float(arr.astype(np.float64).sum()):.17e}")
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    args = ap.parse_args()

    s = _build_solver()
    s.set_gas_state(P0, R_GAS)
    s.set_pyro_mass_source(True)
    s.set_pressure_evolution(True, source_momentum=True)
    s.init_simulation()
    _seed(s)

    print(f"[tdw-removal-probe] steps={args.steps} grid={NR}x{NZ} AB+BGK thermal")
    for _ in range(args.steps):
        s.step()

    digest = _hash(s)
    print(f"[tdw-removal-probe] sha256={digest}")
    return digest


if __name__ == "__main__":
    main()
