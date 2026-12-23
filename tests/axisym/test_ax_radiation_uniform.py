"""Regression: SURFACE_UNIFORM radiation heats EVERY solid cell, not only i=0.

The radiation block lived inside the i==0 elif of the ax TS source kernel
(step_ab_macro_scalar), so the "volumetric S/V" surface radiation reached
only the axis row — the rest of the particle stayed thermally dead (found
via the Zuk-2022 OpenFOAM macro-TGA comparison,: expected
+2.1 K/s at every solid cell, observed +1.9 K/s at ring 0 and +0.000 K/s
at rings 1+).  The fix runs the same block for the i>0 solid branch;
radiation-off configs compile without it (ti.static).
"""

import pytest

pytest.importorskip("taichi")

import taichi as ti  # noqa: E402

from LBM.app import run_case  # noqa: E402

pytestmark = pytest.mark.slow


def _config():
    return {
        "basic": {
            "name": "ax_radiation_uniform_regression",
            "dimension": 2, "axisym": True, "arch": "cpu",
            "type": "configuration", "collision": "bgk", "streaming": "ab",
        },
        "module": {
            "flow": True, "porous_media": True, "temperature": True,
            "chemistry": False, "radiation": True,
        },
        "spaceControl": {"geometry": [0.008, 0.008], "DX": 5e-4},
        "timeControl": {"startTime": 0, "endTime": 0.05, "DT": 1e-3},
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
            "conductivity": {"type": "constant", "value": 0.20487},
            "capacity": {"type": "constant", "value": 1500},
        },
        "geometry": {
            "wood_particle": {
                "type": "sphere", "center": [0, 0.004, 0],
                "radius": 0.003, "volumeFraction": True,
            },
        },
        "initialCondition": {
            "solid": {"particle": {
                "zone": "wood_particle", "type": "poro", "rho": 630,
                "porosity": 0.4, "porousModel": "darcy", "darcy": 2.5e6,
                "exchangeSurface": 100, "exchangeCoef": 1000,
                "emissivity": 0.6,
            }},
            "flow": {"rho": 1.0, "velocity": [0, 0, 0]},
            "thermal": {"T": 305, "TF": 305, "TS": 305},
        },
        "boundaryCondition": {
            "left": {"flow": {"type": "symmetric"},
                     "thermalFluid": {"type": "zeroGradient"},
                     "thermalSolid": {"type": "zeroGradient"}},
            "right": {"flow": {"type": "wall"},
                      "thermalFluid": {"type": "fixedValue", "value": 879},
                      "thermalSolid": {"type": "none"}},
            "down": {"flow": {"type": "wall"},
                     "thermalFluid": {"type": "fixedValue", "value": 879},
                     "thermalSolid": {"type": "none"}},
            "up": {"flow": {"type": "wall"},
                   "thermalFluid": {"type": "fixedValue", "value": 879},
                   "thermalSolid": {"type": "none"}},
        },
        "radiationProperties": {"type": "mean_temp", "Tambient": 879.0},
        "outputControl": {
            "vtk": {"interval": 100000, "path": "vtk_reg", "LOD": 1},
            "log": {"interval": 100000, "LOD": 1},
            "snapshot": {"interval": 100000, "path": "snapshot_reg.yaml"},
        },
    }


def test_surface_radiation_reaches_interior_solid_cells(tmp_path):
    ti.init(arch=ti.cpu, offline_cache=True)
    lb = run_case(_config(), steps=50, mode="verify")
    ts = lb.TS_S.to_numpy() * 1000.0 + 300.0
    jc = 8  # z = 4 mm sphere center row
    axis_rise = ts[0, jc] - 305.0
    interior_rise = ts[5, jc] - 305.0   # r = 2.75 mm, solid
    assert interior_rise > 0.2, (
        f"i>0 solid cell did not heat: rise {interior_rise:.3f} K")
    assert interior_rise > 0.2 * axis_rise, (
        f"interior rise {interior_rise:.3f} K << axis rise {axis_rise:.3f} K")
