"""Fixed-temperature wall cells keep their temperature and heat the gas (README 8.78/8.79).

The flag turns solid cells into a Dirichlet gas-temperature boundary: they stop solving the solid
energy equation and are re-stamped after every macro step. This gate is the mechanical proof of the
two acceptance items that do not need the full 30 s case:

* the pinned cells do not drift (100 steps, < 1e-6 K) -- if the stamp ran before the BC tail, the
  zeroGradient scalar face BC would overwrite the pin (measured 2,400/9,600 cells back at the 305 K
  initial value on the tube case, README 8.79);
* the gas next to the pinned shell is heated -- i.e. the flagged cells really act as a temperature
  boundary and not as an adiabatic block.

Mechanism (README 8.80): a pinned cell is coupled to its gas neighbours by the same interface-flux
model the ax solver uses for ``wallBC`` (``2*k_g/dx`` over each shared face, analytic/exponential in
``a = dt*hA/c_f``, booked into ``TF.dS``), because the pin carries no solid energy equation and is
therefore an infinite-capacity reservoir. Measured on this fixture: 305 K -> 501 K after 10 steps,
778 K after 100 (830 K before the B1 face channel existed: the unflagged bed is a heat sink now).

The general ``solid>=1`` face channel (audit B1: any non-reservoir hot solid couples to its gas across
the face, ``_apply_solid_interface_flux``) is gated by ``tests/scalar/test_3d_solid_face_heat.py``;
here it is the reason the unflagged bed below is allowed to move.
An anti-bounce-back Dirichlet on the single incoming slot was tried first and diverged to -62.9 K
(pinned slot ~30x the gas cell S, BGK overshoot).

One solver, one test: every ``LBM3DSolver`` instance re-specialises the kernels, so three tests would
pay the ~10 min CPU JIT three times (measured on this gate, 2026-11-17).

Acceptance 3/4 (bit-identical A/B without the key, and the particle bed untouched on the real case)
live on the full 30 s case: ``scripts/experiments/probe_fixed_wall.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

WALL_K = 900.0
GAS_K = 305.0
TRANGE = [300.0, 1300.0]
SHELL = 3


def _make_solver():
    s = LBM3DSolver(
        X=0.008, Y=0.008, Z=0.008, dx=0.001, dt=1e-5,
        name="fw_stamp", isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_Trange(TRANGE)
    s.set_solid_Trange(TRANGE)
    s.set_fluid_thermal_diff(3e-3)
    s.set_solid_thermal_diff(3e-3)
    s.init_simulation()
    s.set_BCs([BC_FLOW.periodic] * 4 + [BC_FLOW.wall, BC_FLOW.wall])
    solid = np.zeros((s.nx, s.ny, s.nz))
    solid[SHELL, :, :] = 1.0        # the fixed-wall shell: one solid plane
    solid[6, 2:6, 2:6] = 1.0        # the "particle bed": unflagged, keeps its own energy equation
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


class TestFixedWallStamp:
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
            f"instead of {WALL_K:.0f} K: something later in the step overwrites the stamp (README 8.79)"
        )
        for _ in range(9):
            s.step()
        gas_10 = _kelvin(s.TF)[SHELL + 1]
        bed_10 = _kelvin(s.TS)[6, 2:6, 2:6]

        for _ in range(90):
            s.step()
        solid_t = _kelvin(s.TS)
        bed_100 = _kelvin(s.TS)[6, 2:6, 2:6]
        gas_100 = _kelvin(s.TF)[SHELL + 1]
        far_100 = _kelvin(s.TF)[0, 0, 0]
        drift = float(np.max(np.abs(solid_t[SHELL] - WALL_K)))

        print(
            f"[fw] wall={WALL_K:.0f} K gas0={GAS_K:.0f} K | gas(SHELL+1) before={gas_before.max():.1f} "
            f"10={gas_10.max():.1f} 100={gas_100.max():.1f} far(z=0,100)={far_100:.1f} K | "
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
        # Criterion 4 in miniature, new contract (audit B1): the unflagged bed is a *real* solid with
        # its own energy equation, so it must move when the gas around it is hotter -- but it must not
        # be pinned, i.e. it stays far below the wall value and never locks onto it. Before the B1 fix
        # the bed sat at exactly GAS_K (305.000000 K: no ``solid>=1`` face channel existed at all),
        # which is what this leg now rules out in the other direction.
        # The driving difference is small because the gas around the bed is still ~GAS_K at step 10
        # (only the shell neighbourhood is hot), so the bed creeps: 305.000000 -> 305.018 K. Exact
        # equality with the IC is what "no channel at all" looked like, hence the tight margin.
        assert bed_10.max() > GAS_K + 1.0e-3, (
            f"the unflagged solid bed stayed at {bed_10.min():.6f}..{bed_10.max():.6f} K: the gas/solid"
            f" face channel is missing (audit B1)"
        )
        assert bed_100.max() > bed_10.max(), (
            f"the unflagged solid bed stopped heating ({bed_10.max():.4f} ->"
            f" {bed_100.max():.4f} K): the face channel is not being booked every step"
        )
        assert bed_100.max() < WALL_K - 100.0, (
            f"the unflagged solid bed reached {bed_100.max():.1f} K, close to the {WALL_K:.0f} K wall:"
            f" the pin leaked into cells that must keep their own energy equation"
        )
