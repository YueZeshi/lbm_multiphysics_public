"""Quantitative AX radiation validation: thermally-thin (lumped) limit.

Radiation in the solver is a *surface* heat-flux boundary
(``q = eps*sigma*(S/V)*(Tamb^4 - T^4)`` applied as
``dTS += q*dt/volumetric_heat_capacity`` — see ``common/_thermal_base.py``
``solid_radiation`` and ``LBM2D/_step_sources.py:791``).  For a thermally-thin
particle (internal conduction fast, Bi_rad << 1) the whole body is at one
temperature and follows the lumped ODE

    dT/dt = -C*(T^4 - Tamb^4),   C = eps*sigma*(S/V)/(rho_app*cp).

This test pins the surface-to-volume ratio explicitly
(``radiationProperties.surfaceSV``) and disables gas-solid exchange and flow,
so the ONLY heat input to the solid is the radiative source.  The solver's
mean (centre) solid temperature is then compared, point by point, against the
analytic ``radiative_lumped_temperature`` from ``conduction_oracle``.

Because the source is applied uniformly (``surfaceAreaMode: volumetricSV`` with
the same ``S/V`` that a sphere of the given radius carries), the total radiated
power equals the physical surface area times ``eps*sigma*(Tamb^4-T^4)`` and the
body heats perfectly uniformly — the exact lumped limit.
"""


import numpy as np
import pytest

pytest.importorskip("taichi")

import taichi as ti  # noqa: E402
from conduction_oracle import radiative_lumped_temperature  # noqa: E402

from LBM.app import run_case  # noqa: E402

pytestmark = pytest.mark.slow

# --- physical constants / parameters (SI) -----------------------------------
SIGMA = 5.670374e-8
T_I = 305.0          # initial solid temperature [K]
T_AMB = 879.0        # radiation ambient [K]
EMIS = 0.6           # particle emissivity
RADIUS = 0.003       # sphere radius [m]
SV = 3.0 / RADIUS    # surface-to-volume of a sphere [1/m] = 1000
RHO_APP = 630.0      # frozen apparent (bulk) density [kg/m^3]
CP = 1500.0          # solid specific heat [J/(kg K)]
# solver lumped coefficient C = eps*sigma*SV/(rho_app*cp)
C = EMIS * SIGMA * SV / (RHO_APP * CP)

GATE_ABS = 2.0       # absolute K tolerance on the centre temperature
GATE_SHAPE = 0.05    # relative tolerance on the nonlinear (T^4) shape ratio


def _config(steps):
    return {
        "basic": {
            "name": "ax_radiation_lumped_gate",
            "dimension": 2, "axisym": True, "arch": "cpu",
            "type": "configuration", "collision": "bgk", "streaming": "ab",
        },
        "module": {
            "flow": True, "porous_media": True, "temperature": True,
            "chemistry": False, "radiation": True,
        },
        "spaceControl": {"geometry": [0.008, 0.008], "DX": 5e-4},
        "timeControl": {"startTime": 0, "endTime": steps * 1e-3, "DT": 1e-3},
        "flowProperties": {
            "eos": "incompressible",
            "viscosity": {"type": "constant", "value": 1.5e-5},
        },
        "thermalPropertiesFluid": {
            "normalize": {"Trange": [300, 1300]},
            "thermalDiff": {"type": "constant", "value": 1e-4},
            "conductivity": {"type": "constant", "value": 0.0258},
            "capacity": {"type": "constant", "value": 1000},
        },
        "thermalPropertiesSolid": {
            "normalize": {"Trange": [300, 1300]},
            "thermalDiff": {"type": "constant", "value": 2.17e-7},
            "conductivity": {"type": "constant", "value": 20.0},  # high -> thermally thin
            "capacity": {"type": "constant", "value": CP},
        },
        "geometry": {
            "wood_particle": {
                "type": "sphere", "center": [0, 0.004, 0],
                "radius": RADIUS, "volumeFraction": True,
            },
        },
        "initialCondition": {
            "solid": {"particle": {
                "zone": "wood_particle", "type": "poro", "rho": RHO_APP,
                "porosity": 0.4, "porousModel": "darcy", "darcy": 2.5e6,
                "exchangeSurface": 100, "exchangeCoef": 0.0,  # isolate radiation
                "emissivity": EMIS,
            }},
            "flow": {"rho": 1.0, "velocity": [0, 0, 0]},
            "thermal": {"T": T_I, "TF": T_I, "TS": T_I},
        },
        "boundaryCondition": {
            "left": {"flow": {"type": "symmetric"},
                     "thermalFluid": {"type": "zeroGradient"},
                     "thermalSolid": {"type": "zeroGradient"}},
            "right": {"flow": {"type": "wall"},
                      "thermalFluid": {"type": "fixedValue", "value": T_AMB},
                      "thermalSolid": {"type": "none"}},
            "down": {"flow": {"type": "wall"},
                     "thermalFluid": {"type": "fixedValue", "value": T_AMB},
                     "thermalSolid": {"type": "none"}},
            "up": {"flow": {"type": "wall"},
                   "thermalFluid": {"type": "fixedValue", "value": T_AMB},
                   "thermalSolid": {"type": "none"}},
        },
        "radiationProperties": {
            "type": "mean_temp", "Tambient": T_AMB,
            "surfaceAreaMode": "volumetricSV", "surfaceSV": SV,
        },
        "outputControl": {
            "vtk": {"interval": 100000, "path": "vtk_radl", "LOD": 1},
            "log": {"interval": 100000, "LOD": 1},
            "snapshot": {"interval": 100000, "path": "snapshot_radl.yaml"},
        },
    }


def _centre_temperature(steps):
    """Run ``steps`` and return the physical centre solid temperature [K]."""
    try:
        ti.reset()
    except Exception:
        pass
    ti.init(arch=ti.cpu, offline_cache=True)
    lb = run_case(_config(steps), steps=steps, mode="verify")
    ts = lb.TS_S.to_numpy() * 1000.0 + 300.0  # physical T from normalized S
    jc = 8  # z = 4 mm sphere-centre row (geometry z-extent 0.008, DX 5e-4)
    return float(ts[0, jc])


def test_ax_radiation_lumped_against_oracle():
    times = [0.05, 0.10, 0.20]
    steps_list = [int(round(t / 1e-3)) for t in times]
    solver_T = [_centre_temperature(s) for s in steps_list]
    model_T = [radiative_lumped_temperature(np.array([0.0, t]), T_I, T_AMB, C)[-1]
               for t in times]

    for t, t_s, t_m in zip(times, solver_T, model_T):
        rise_solver = t_s - T_I
        rise_model = t_m - T_I
        print(f"[ax rad lumped] t={t:0.2f}s  solverΔT={rise_solver:+.3f} K  "
              f"modelΔT={rise_model:+.3f} K  (C={C:.3e})")
        # (1) must heat toward ambient (correct sign)
        assert rise_solver > 0.1, f"radiation did not heat the solid: ΔT={rise_solver}"
        # (2) magnitude within tolerance (validates eps, S/V, rho_app*cp divisor)
        assert abs(t_s - t_m) < GATE_ABS, (
            f"centre T {t_s:.2f} K deviates from lumped model {t_m:.2f} K "
            f"by {abs(t_s - t_m):.2f} K (> {GATE_ABS} K)")

    # (3) nonlinear (T^4) shape: heating rate must slow as T -> Tamb.
    #     Compare the solver's rise ratio between 0.10 and 0.05 s with the model's.
    solver_ratio = (solver_T[1] - T_I) / (solver_T[0] - T_I)
    model_ratio = (model_T[1] - T_I) / (model_T[0] - T_I)
    print(f"[ax rad shape] rise ratio(0.10/0.05)solver={solver_ratio:.3f} "
          f"model={model_ratio:.3f}")
    assert abs(solver_ratio - model_ratio) / model_ratio < GATE_SHAPE, (
        f"radiation heating-rate shape (T^4 slowing) mismatch: "
        f"solver ratio {solver_ratio:.3f} vs model {model_ratio:.3f}")
