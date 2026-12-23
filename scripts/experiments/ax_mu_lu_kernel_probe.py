# -*- coding: utf-8 -*-
"""Read the lattice viscosity the ax kernel actually computes from ``_mu_lu``.

Role:
    direct measurement of the unit chain of ``AxialFlowSolver._mu_lu(i, j)`` --
    what ``nu_lu`` does the collision and the Darcy drag really see, with no
    dynamical amplification in between.  Behavioural legs can only bound a unit
    error through the flow they drive; this reads the number itself.
Callers:
    manual, and cited by ``tests/axisym/test_ax_mu_of_temperature.py`` (the
    docstring of leg (1)) for the measured value 0.050000 / rel 1.5e-8 and for the
    axis-readout amplification (a 1.5e-8 difference in nu shows up as 2.0e-4 in
    u_max, which is why that leg uses the ring-weighted flux instead).

Run:
    PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/ax_mu_lu_kernel_probe.py
"""
from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import taichi as ti

logging.disable(logging.CRITICAL)
ti.init(arch=ti.cpu, offline_cache=True)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

import LBM  # noqa: E402
from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import (  # noqa: E402
    BC_FLOW,
    COLLISION_MODEL,
    STREAMING_MODEL,
)

NR, NZ = 8, 8
NU_TARGET = 0.05
T_REF = 305.0
TS_SUTH = 170.0

_S = None


def _build():
    As = NU_TARGET * (T_REF + TS_SUTH) / T_REF ** 1.5
    s = LBM2DAxialSolver(Lx=float(NR), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                         isPoro=True, isThermal=True,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.set_viscosity_sutherland(As, TS_SUTH)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.solid.fill(0.5)
    s.coefDarcy.fill(2.0)
    s.coefForchheimer.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_fluid_Trange([250.0, 2300.0])
    s.set_solid_Trange([250.0, 2300.0])
    s.set_fluid_thermal_diff(0.05)
    S = np.float32((T_REF - 250.0) / 2050.0)
    s.TF_S.from_numpy(np.full((s.nr, s.nz), S, dtype=np.float32))
    s.TS_S.from_numpy(np.full((s.nr, s.nz), S, dtype=np.float32))
    s.init_simulation()
    return s, As


OUT = ti.field(dtype=float, shape=(4,))


@ti.kernel
def _probe():
    # _S is resolved at trace time (the kernel compiles on first call), so the
    # module global must already hold the solver by then.
    OUT[0] = _S.flow._mu_lu(3, 3)
    OUT[1] = _S.flow._mu_lu(3, 3) / ti.max(_S.rho[3, 3], 1e-12)
    OUT[2] = _S.TF_v_ref + _S.TF_S[3, 3] * _S.TF_v_scale
    OUT[3] = _S.visco


def main() -> int:
    global _S
    print(f"LBM.__file__ = {LBM.__file__}")
    _S, As = _build()
    _probe()
    mu, nu, T, visco = [float(x) for x in OUT.to_numpy()]
    rel = (nu - NU_TARGET) / NU_TARGET
    print(f"As (f64)                    = {As!r}")
    print(f"T seen by the kernel        = {T!r}   (prescribed {T_REF})")
    print(f"mu_lu from _mu_lu           = {mu!r}")
    print(f"nu_lu = mu_lu / rho         = {nu!r}   target {NU_TARGET!r}"
          f"   rel {rel:+.3e}")
    print(f"visco (NOT read on this path) = {visco!r}  <- the constructor default "
          f"the bug used to run the whole case on")
    ok = abs(rel) < 1e-6
    print("VERDICT:", "unit chain exact on the kernel side" if ok
          else f"UNIT CHAIN OFF BY {rel:.3e} -- check dt/dx^2 and the rho division")
    if not ok:
        return 1
    print("Note: this is the direct half. The behavioural half is leg (1) of "
          "tests/axisym/test_ax_mu_of_temperature.py, which reads the ring-weighted "
          "flux because u_max amplifies a 1.5e-8 nu difference to 2.0e-4.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
