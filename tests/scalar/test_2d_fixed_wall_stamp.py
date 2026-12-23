"""Fixed-temperature wall cells in LBM2D: pinned temperature + gas-side heat.

Role:
    Gate for ``LBM2D/_interface_heat.py::_stamp_fixed_wall_temperature`` and
    ``set_fixed_wall_temperature`` (3D parity, README 8.78/8.79 contract on the 2D
    solver): flagged ``solid>=1`` cells stop solving the solid energy equation, are
    re-pinned after every macro step, and heat the adjacent gas through the analytic
    wall-flux coupling.
Callers:
    ``make test-slow`` / ``pytest -m slow``; 3D twin ``tests/scalar/test_3d_fixed_wall_stamp.py``.

Why this exists: ``geometry.<zone>.fixedWall`` used to raise on every non-3D solver.
The 2D stamp must hold the pin across the scalar macro recovery (which rewrites TS.S)
and must not leak into unflagged solid cells -- both are mechanical teeth below.
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, STREAMING_MODEL

pytestmark = pytest.mark.slow

WALL_K = 900.0
GAS_K = 305.0
TRANGE = [300.0, 1300.0]
SHELL = 3


def _make_solver():
    s = LBM2DSolver(
        X=0.008, Y=0.008, dx=0.001, dt=1e-5,
        name="fw_stamp_2d", isThermal=True,
        streaming_model=STREAMING_MODEL.AB,
    )
    s.set_fluid_Trange(TRANGE)
    s.set_solid_Trange(TRANGE)
    s.set_fluid_thermal_diff(3e-3)
    s.set_solid_thermal_diff(3e-3)
    s.init_simulation()
    s.set_BCs([BC_FLOW.periodic, BC_FLOW.periodic, BC_FLOW.wall, BC_FLOW.wall])
    solid = np.zeros((s.nx, s.ny, s.nz))
    solid[SHELL, :, :] = 1.0        # the fixed-wall shell: one solid plane
    solid[6, 2:6, :] = 1.0          # the "particle bed": unflagged, keeps its own energy equation
    s.set_porous_solid(solid, 0.0, 630.0, exchange_surface=1.0e4, exchange_coef=2.0)
    s.TS.S.fill((GAS_K - TRANGE[0]) / (TRANGE[1] - TRANGE[0]))
    s.TF.S.fill((GAS_K - TRANGE[0]) / (TRANGE[1] - TRANGE[0]))
    zone = np.zeros_like(solid)
    zone[SHELL, :, :] = 1.0
    s.set_fixed_wall_temperature(WALL_K, zone)
    s.init_kernel()
    return s


def _kelvin(field):
    return field.v_ref + field.S.to_numpy() * field.v_scale


class TestFixedWallStamp2D:
    def test_pinned_shell_holds_its_temperature_and_heats_the_gas(self):
        s = _make_solver()
        # Teeth: the flag covers exactly the declared shell plane.
        assert s._fixed_wall_count == s.ny * s.nz, (
            f"flag covers {s._fixed_wall_count} cells, expected {s.ny * s.nz}"
        )

        # The pin is a per-step property: the loaded IC (305 K) is replaced by the first stamp.
        gas_before = _kelvin(s.TF)[SHELL + 1]
        s.step()
        shell1 = _kelvin(s.TS)[SHELL]
        step1_drift = float(np.max(np.abs(shell1 - WALL_K)))
        assert step1_drift < 1.0e-6, (
            f"after 1 step the pinned shell reads {shell1.mean():.1f} K (max drift {step1_drift:.3e} K) "
            f"instead of {WALL_K:.0f} K: something later in the step overwrites the stamp"
        )
        for _ in range(9):
            s.step()
        gas_10 = _kelvin(s.TF)[SHELL + 1]
        bed_10 = _kelvin(s.TS)[6, 2:6, 0]

        for _ in range(90):
            s.step()
        solid_t = _kelvin(s.TS)
        bed_100 = _kelvin(s.TS)[6, 2:6, 0]
        gas_100 = _kelvin(s.TF)[SHELL + 1]
        far_100 = _kelvin(s.TF)[0, 0, 0]
        drift = float(np.max(np.abs(solid_t[SHELL] - WALL_K)))

        print(
            f"[fw2d] wall={WALL_K:.0f} K gas0={GAS_K:.0f} K | gas(SHELL+1) before={gas_before.max():.1f} "
            f"10={gas_10.max():.1f} 100={gas_100.max():.1f} far(0,0)={far_100:.1f} K | "
            f"drift100={drift:.2e} K | bed10={bed_10.min():.3f}..{bed_10.max():.3f} K"
            f" bed100={bed_100.min():.3f}..{bed_100.max():.3f} K"
        )

        assert np.all(np.isfinite(solid_t)), "solid temperature went non-finite"
        assert drift < 1.0e-6, f"pinned shell drifted by {drift:.3e} K in 100 steps"
        assert gas_10.max() > GAS_K + 5.0, (
            f"gas next to the pinned wall only reached {gas_10.max():.1f} K in 10 steps: "
            "the pinned cells act as an adiabatic block instead of a temperature boundary"
        )
        assert gas_100.max() > gas_10.max(), "the gas next to the wall stopped heating"
        assert gas_100.max() > far_100 + 1.0, "the heating does not decay away from the wall"
        # The unflagged bed is a real solid with its own energy equation: it must move when the
        # gas around it is hotter, but it must not be pinned (no leak from the flag).
        assert bed_10.max() > GAS_K + 1.0e-3, (
            f"the unflagged solid bed stayed at {bed_10.min():.6f}..{bed_10.max():.6f} K: the gas/solid"
            f" face channel is missing"
        )
        assert bed_100.max() > bed_10.max(), (
            f"the unflagged solid bed stopped heating ({bed_10.max():.4f} ->"
            f" {bed_100.max():.4f} K): the face channel is not being booked every step"
        )
        assert bed_100.max() < WALL_K - 100.0, (
            f"the unflagged solid bed reached {bed_100.max():.1f} K, close to the {WALL_K:.0f} K wall:"
            f" the pin leaked into cells that must keep their own energy equation"
        )
