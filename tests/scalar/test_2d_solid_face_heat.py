"""``solid>=1`` gas/solid face heat channel in LBM2D -- parity with LBM3D B1 / ax.

Role:
    Gate for ``LBM2D/_interface_heat.py::_apply_solid_interface_flux`` (and its host
    census ``_ensure_solid_face_exchange``): a gas cell next to a non-reservoir
    ``solid>=1`` cell exchanges heat across the shared face with the same arithmetic
    as LBM3D/ax (``h = 2*k_g/dx``, analytic/exponential decay, both ledgers from one
    expression).
Callers:
    ``make test-slow`` / ``pytest -m slow``; parity with
    ``tests/scalar/test_3d_solid_face_heat.py`` and the ax interface kernel.

Why this exists: 2D used to have **no** face channel at all -- ``_split_macro_temperature``
only books the volumetric exchange for ``0<solid<1``, and a ``solid>=1`` neighbour makes the
D2Q5 gas populations bounce back unchanged (adiabatic). This gate pins the newly added
2D channel to the 3D/ax model: same ``h = 2*k_g/dx`` over one shared face, same
capacities per control volume, exactly opposite bookings in the two ledgers.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import STREAMING_MODEL

pytestmark = pytest.mark.slow

DX = 1e-3
DT = 1e-3
T_WALL = 1200.0
T_GAS = 300.0
CP_S = 1800.0
RHO_S = 2600.0
RHO_G = 0.8
TRANGE = [200.0, 2400.0]
STEPS = 40
N = 8


def _kelvin(field):
    return field.v_ref + field.S.to_numpy() * field.v_scale


def _make_solver():
    s = LBM2DSolver(
        X=N * DX, Y=N * DX, dx=DX, dt=DT,
        name="solid_face_heat_2d", isThermal=True,
        streaming_model=STREAMING_MODEL.AB,
    )
    s.set_solid_capacity(CP_S)
    s.set_fluid_Trange(TRANGE)
    s.set_solid_Trange(TRANGE)
    s.init_simulation()
    solid = np.zeros((s.nx, s.ny, s.nz))
    solid[0, :, :] = 1.0                     # one solid plane, no fixedWall flag anywhere
    s.solid.from_numpy(solid)
    s.rhos.fill(RHO_S)
    s.rho.fill(RHO_G)
    s.v.fill(ti.Vector([0.0, 0.0, 0.0]))
    s.TF.S.fill((T_GAS - s.TF.v_ref) / s.TF.v_scale)
    s.TS.S.fill((T_WALL - s.TS.v_ref) / s.TS.v_scale)
    s.init_kernel()
    return s


class TestSolidFaceHeat2D:
    def test_face_channel_books_the_3d_heat_and_heats_the_gas(self):
        s = _make_solver()
        gas_idx = (1, 4, 0)
        wall_idx = (0, 4, 0)
        far_idx = (4, 4, 0)

        # Teeth 1: the census must find exactly this geometry (a non-reservoir solid plane).
        assert s._ensure_solid_face_exchange() is True, (
            "the host census found no gas cell next to a non-reservoir solid>=1 cell, so the"
            " 2D interface kernel would never launch on this fixture"
        )

        # The booking is the documented algebra: h = 2*k_g/dx over one shared face of
        # area dx (per unit depth) -> hA = 2*k_g; capacities are the per-depth control
        # volumes the kernel divides by, decay is analytic (monotone for any a).
        alpha = float(s.TF.thermal_diff)                 # m^2/s (CONSTANT diffusivity model)
        cv_g = float(s.TF.cm) * float(s.rho[gas_idx])
        cv_s = float(s.TS.cm) * float(s.rhos[wall_idx])
        c_g = cv_g * DX ** 2
        c_s = cv_s * DX ** 2
        h_a = 2.0 * alpha * cv_g
        a = DT * h_a * (1.0 / c_g + 1.0 / c_s)
        q = (T_GAS - T_WALL) * h_a * DT * ((1.0 - math.exp(-a)) / a)
        print(
            f"[face2d] alpha={alpha:.3e} cv_g={cv_g:.1f} cv_s={cv_s:.1f} a={a:.4e} q={q:.6e} J/m"
        )

        s.apply_solid_interface_flux()
        d_gas = float(s.TF.dS[gas_idx]) * c_g * float(s.TF.v_scale)
        d_sol = float(s.TS.dS[wall_idx]) * c_s * float(s.TS.v_scale)
        print(f"[face2d] booking gas={d_gas:.6e} J/m solid={d_sol:.6e} J/m (analytic q={q:.6e})")

        assert d_gas == pytest.approx(-q, rel=1e-5), (
            f"the gas side booked {d_gas:.6e} instead of {-q:.6e}: the 2D face conductance or"
            f" capacity basis drifted from the 3D/ax model (h=2*k_g/dx)"
        )
        assert d_sol == pytest.approx(q, rel=1e-5), (
            f"the solid side booked {d_sol:.6e} instead of {q:.6e}: the two roles no longer share"
            f" one expression"
        )
        # Teeth 2: the pair closes internal energy exactly (no boundary flux on this fixture).
        assert abs(d_gas + d_sol) <= 1e-6 * abs(q), (
            f"the two ledgers do not cancel ({d_gas:.6e} + {d_sol:.6e}): energy is created or lost"
        )

        # Teeth 3: the channel must move the gas -- before the 2D face channel the gas next to a
        # solid>=1 plane stayed at exactly the initial value (adiabatic bounce-back).
        before = float(_kelvin(s.TF)[gas_idx])
        for _ in range(STEPS):
            s.step()
        gas_t = float(_kelvin(s.TF)[gas_idx])
        far_t = float(_kelvin(s.TF)[far_idx])
        print(f"[face2d] gas next to wall {before:.3f} -> {gas_t:.3f} K, far cell {far_t:.3f} K")
        assert np.isfinite(gas_t), "gas temperature went non-finite"
        assert gas_t > T_GAS + 200.0, (
            f"the gas next to a {T_WALL:.0f} K solid face only reached {gas_t:.3f} K in {STEPS}"
            f" steps (initial {T_GAS:.0f} K): the 2D solid>=1 face is adiabatic again"
        )
        assert gas_t > far_t + 100.0, (
            f"the gas next to the wall ({gas_t:.1f} K) is no hotter than the far cell"
            f" ({far_t:.1f} K): the heating is not local to the face"
        )

        # Teeth 4: a reservoir wall must NOT be booked twice. Flag the same plane as fixedWall and
        # the census has to come back empty (the stamp already couples it with 1/c_s -> 0).
        s.is_fixed_wall.from_numpy(np.ones((s.nx, s.ny, s.nz), dtype=np.int8))
        s._solid_face_exchange = None
        assert s._ensure_solid_face_exchange() is False, (
            "the census still reports a face exchange when every solid>=1 cell is a fixedWall"
            " reservoir: the stamp and this kernel would both book the same heat"
        )
