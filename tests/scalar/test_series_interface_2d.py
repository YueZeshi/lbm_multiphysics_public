"""``interfaceConductance: series`` in LBM2D -- the solid half-cell resistance on the face.

Role:
    Gate for the ``series`` arm of ``LBM2D/_interface_heat.py::_solid_face_heat`` (OI-15,
    ``docs/design/interface_heat_series_resistance.md``): the resolved 2D gas/solid face
    conductance must become ``h = 2*k_g*k_s/(dx*(k_g+k_s))`` -- the historical
    ``h = 2*k_g/dx`` (``gas``) times ``k_s/(k_g+k_s)`` -- with the same analytic decay and
    the same two-sided booking.
Callers:
    ``make test-slow`` / ``pytest -m slow``; host algebra/loader legs live in
    ``tests/core/test_thermal_series_interface.py``.

One solver, one test: a second instance re-specialises the Taichi kernels (slow-tier, R59).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import taichi as ti

from LBM.common._thermal_base import series_interface_conductance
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
        name="series_interface_2d", isThermal=True,
        streaming_model=STREAMING_MODEL.AB,
    )
    s._solid_interface_series = True          # loader arm: thermalPropertiesSolid.interfaceConductance
    s.set_solid_capacity(CP_S)
    s.set_fluid_Trange(TRANGE)
    s.set_solid_Trange(TRANGE)
    s.init_simulation()
    solid = np.zeros((s.nx, s.ny, s.nz))
    solid[0, :, :] = 1.0
    s.solid.from_numpy(solid)
    s.rhos.fill(RHO_S)
    s.rho.fill(RHO_G)
    s.v.fill(ti.Vector([0.0, 0.0, 0.0]))
    s.TF.S.fill((T_GAS - s.TF.v_ref) / s.TF.v_scale)
    s.TS.S.fill((T_WALL - s.TS.v_ref) / s.TS.v_scale)
    s.init_kernel()
    return s


class TestSeriesInterface2D:
    def test_series_books_the_series_conductance_not_the_gas_only_one(self):
        s = _make_solver()
        gas_idx = (1, 4, 0)
        wall_idx = (0, 4, 0)

        assert s._solid_interface_series is True
        assert s._ensure_solid_face_exchange() is True

        alpha = float(s.TF.thermal_diff)
        cv_g = float(s.TF.cm) * float(s.rho[gas_idx])
        cv_s = float(s.TS.cm) * float(s.rhos[wall_idx])
        k_gas = alpha * cv_g
        # constant conductivity model -> the host-side value is TS.cond (shapeFactor 1, no Rosseland)
        k_solid = float(s.TS.cond) * float(s.TS.shapeFactor[None])
        c_g = cv_g * DX ** 2
        c_s = cv_s * DX ** 2

        h_gas = 2.0 * k_gas / DX
        h_series = series_interface_conductance(k_gas, k_solid, DX)
        assert h_series == pytest.approx(h_gas * k_solid / (k_gas + k_solid), rel=1e-12)
        assert h_series < h_gas

        # the kernel passes the AREA-INTEGRATED conductance h_a = h*DX (2D: per unit
        # depth, A = DX) and cell capacities c = cv*DX**2
        a = DT * (h_series * DX) * (1.0 / c_g + 1.0 / c_s)
        q_series = (T_GAS - T_WALL) * (h_series * DX) * DT * ((1.0 - math.exp(-a)) / a)
        a_gas = DT * (h_gas * DX) * (1.0 / c_g + 1.0 / c_s)
        q_gas = (T_GAS - T_WALL) * (h_gas * DX) * DT * ((1.0 - math.exp(-a_gas)) / a_gas)
        print(
            f"[series2d] k_gas={k_gas:.4e} k_solid={k_solid:.4f} h_gas={h_gas:.4e}"
            f" h_series={h_series:.4e} q_gas={q_gas:.6e} q_series={q_series:.6e} J/m"
        )

        s.apply_solid_interface_flux()
        d_gas = float(s.TF.dS[gas_idx]) * c_g * float(s.TF.v_scale)
        d_sol = float(s.TS.dS[wall_idx]) * c_s * float(s.TS.v_scale)
        print(f"[series2d] booking gas={d_gas:.6e} solid={d_sol:.6e} J/m")

        assert d_gas == pytest.approx(-q_series, rel=1e-5), (
            f"the gas side booked {d_gas:.6e} J/m instead of the series value {-q_series:.6e}:"
            " the `series` arm did not add the solid half-cell (or kept h=2*k_g/dx)"
        )
        assert d_sol == pytest.approx(q_series, rel=1e-5)
        assert abs(d_gas + d_sol) <= 1e-6 * abs(q_series)
        # The series booking is strictly smaller than the gas-only booking (the added resistance
        # must NOT be silently ignored: a no-op arm would land on q_gas).
        assert abs(d_gas) < abs(q_gas), "series booking equals the gas-only one: the arm is a no-op"
        # the arms differ by h and by the analytic decay ratio at their own ``a``
        expected_ratio = (h_series / h_gas) * (
            ((1.0 - math.exp(-a)) / a) / ((1.0 - math.exp(-a_gas)) / a_gas))
        assert abs(d_gas) / abs(q_gas) == pytest.approx(expected_ratio, rel=2e-4)

        # The channel still moves the gas (no thermal lock-up from the smaller conductance).
        before = float(_kelvin(s.TF)[gas_idx])
        for _ in range(STEPS):
            s.step()
        gas_t = float(_kelvin(s.TF)[gas_idx])
        far_t = float(_kelvin(s.TF)[4, 4, 0])
        print(f"[series2d] gas {before:.3f} -> {gas_t:.3f} K, far {far_t:.3f} K")
        assert np.isfinite(gas_t)
        assert gas_t > T_GAS + 50.0, (
            f"the gas next to the {T_WALL:.0f} K solid face only reached {gas_t:.3f} K: the"
            " series arm silently disabled the face channel"
        )
        assert gas_t > far_t + 20.0
